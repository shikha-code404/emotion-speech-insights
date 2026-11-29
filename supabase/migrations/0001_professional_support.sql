-- Professional support: directory, accounts with roles, consent-based sharing of DASS-21 screening results.
-- Run once in the Supabase SQL editor (or `supabase db push`). Row Level Security is the access boundary:
-- the anon key is public, so every rule here must hold even if someone calls the database API directly.
-- Only DASS-21 scores, bands and the date are ever stored from a result. No answers, no voice results, no audio.

-- ---------------------------------------------------------------------------
-- Tables
-- ---------------------------------------------------------------------------

create table public.profiles (
  id uuid primary key references auth.users (id) on delete cascade,
  role text not null default 'user' check (role in ('user', 'doctor', 'admin')),
  created_at timestamptz not null default now()
);

create table public.doctors (
  id uuid primary key references public.profiles (id) on delete cascade,
  name text not null check (char_length(btrim(name)) between 2 and 120),
  profession text not null check (profession in ('Psychiatrist', 'Clinical Psychologist', 'Counsellor')),
  registration_body text not null check (registration_body in ('NMC', 'RCI')),
  registration_number text not null check (char_length(btrim(registration_number)) between 2 and 60),
  city text not null check (char_length(btrim(city)) between 2 and 80),
  status text not null default 'pending' check (status in ('pending', 'approved', 'rejected')),
  created_at timestamptz not null default now(),
  decided_at timestamptz
);

-- Kept after account deletion: it holds only internal ids, the decision and the time.
create table public.approval_log (
  id bigint generated always as identity primary key,
  admin_id uuid not null,
  doctor_id uuid not null,
  action text not null check (action in ('approved', 'rejected')),
  created_at timestamptz not null default now()
);

-- A shared screening result: scores, bands and date only.
create table public.responses (
  id uuid primary key,
  user_id uuid not null references public.profiles (id) on delete cascade,
  taken_on date not null,
  depression_score smallint not null check (depression_score between 0 and 42),
  depression_band text not null check (depression_band in ('Normal', 'Mild', 'Moderate', 'Severe', 'Extremely Severe')),
  anxiety_score smallint not null check (anxiety_score between 0 and 42),
  anxiety_band text not null check (anxiety_band in ('Normal', 'Mild', 'Moderate', 'Severe', 'Extremely Severe')),
  stress_score smallint not null check (stress_score between 0 and 42),
  stress_band text not null check (stress_band in ('Normal', 'Mild', 'Moderate', 'Severe', 'Extremely Severe')),
  created_at timestamptz not null default now(),
  unique (id, user_id)
);

create table public.shares (
  id uuid primary key default gen_random_uuid(),
  response_id uuid not null,
  user_id uuid not null default auth.uid(),
  doctor_id uuid not null references public.doctors (id) on delete cascade,
  created_at timestamptz not null default now(),
  revoked_at timestamptz,
  -- A share can only point at a response owned by the same user.
  foreign key (response_id, user_id) references public.responses (id, user_id) on delete cascade
);
create unique index shares_one_active on public.shares (response_id, doctor_id) where revoked_at is null;
create index shares_doctor on public.shares (doctor_id) where revoked_at is null;
create index shares_user on public.shares (user_id);

create table public.notes (
  id uuid primary key default gen_random_uuid(),
  share_id uuid not null references public.shares (id) on delete cascade,
  doctor_id uuid not null default auth.uid() references public.doctors (id) on delete cascade,
  body text not null check (char_length(btrim(body)) between 1 and 1000),
  created_at timestamptz not null default now()
);
create index notes_share on public.notes (share_id);

create table public.professionals (
  id uuid primary key default gen_random_uuid(),
  name text not null,
  profession text not null check (profession in ('Psychiatrist', 'Clinical Psychologist', 'Counsellor')),
  registration_body text not null check (registration_body in ('NMC', 'RCI')),
  registration_number text not null,
  city text not null,
  languages text[] not null default '{}',
  contact_url text not null check (contact_url ~ '^(https://|mailto:|tel:)'),
  verified boolean not null default false,
  created_at timestamptz not null default now()
);

-- ---------------------------------------------------------------------------
-- Helper functions (security definer: they read tables without recursing into RLS)
-- ---------------------------------------------------------------------------

create function public.my_role() returns text
language sql stable security definer set search_path = '' as
$$ select role from public.profiles where id = auth.uid() $$;

create function public.is_approved_doctor(p_doctor uuid) returns boolean
language sql stable security definer set search_path = '' as
$$ select exists (
     select 1 from public.doctors d join public.profiles p on p.id = d.id
     where d.id = p_doctor and d.status = 'approved' and p.role = 'doctor') $$;

-- True only for an approved doctor looking at a result with an active (not revoked) share addressed to them.
create function public.doctor_can_read_response(p_response uuid) returns boolean
language sql stable security definer set search_path = '' as
$$ select public.is_approved_doctor(auth.uid()) and exists (
     select 1 from public.shares s
     where s.response_id = p_response and s.doctor_id = auth.uid() and s.revoked_at is null) $$;

create function public.doctor_can_read_share(p_share uuid) returns boolean
language sql stable security definer set search_path = '' as
$$ select public.is_approved_doctor(auth.uid()) and exists (
     select 1 from public.shares s
     where s.id = p_share and s.doctor_id = auth.uid() and s.revoked_at is null) $$;

create function public.owns_share(p_share uuid) returns boolean
language sql stable security definer set search_path = '' as
$$ select exists (select 1 from public.shares s where s.id = p_share and s.user_id = auth.uid()) $$;

-- Sign-up: create the profile (and, for doctors, a PENDING application). The role can never be set to admin
-- and the status can never be chosen by the person signing up.
create function public.handle_new_user() returns trigger
language plpgsql security definer set search_path = '' as
$$
declare
  meta jsonb := coalesce(new.raw_user_meta_data, '{}'::jsonb);
  v_role text := case when meta ->> 'role' = 'doctor' then 'doctor' else 'user' end;
begin
  insert into public.profiles (id, role) values (new.id, v_role);
  if v_role = 'doctor' then
    insert into public.doctors (id, name, profession, registration_body, registration_number, city)
    values (new.id, btrim(meta ->> 'name'), meta ->> 'profession', meta ->> 'registration_body',
            btrim(meta ->> 'registration_number'), btrim(meta ->> 'city'));
  end if;
  return new;
end
$$;

create trigger on_auth_user_created after insert on auth.users
for each row execute function public.handle_new_user();

-- The only way to change a doctor's status. Checks the caller is an admin and logs the decision atomically.
create function public.admin_decide_doctor(p_doctor uuid, p_decision text) returns void
language plpgsql security definer set search_path = '' as
$$
begin
  if public.my_role() is distinct from 'admin' then
    raise exception 'not_admin' using errcode = '42501';
  end if;
  if p_decision is null or p_decision not in ('approved', 'rejected') then
    raise exception 'bad_decision' using errcode = '22023';
  end if;
  update public.doctors set status = p_decision, decided_at = now()
  where id = p_doctor and status <> p_decision;
  if not found then
    raise exception 'doctor_not_found_or_unchanged' using errcode = 'P0002';
  end if;
  insert into public.approval_log (admin_id, doctor_id, action) values (auth.uid(), p_doctor, p_decision);
end
$$;

-- ---------------------------------------------------------------------------
-- Privileges: start from nothing, then grant the minimum (Supabase grants everything by default)
-- ---------------------------------------------------------------------------

revoke all on public.profiles, public.doctors, public.approval_log, public.responses, public.shares,
              public.notes, public.professionals from anon, authenticated;

grant select on public.professionals to anon, authenticated;
grant select on public.profiles, public.doctors, public.approval_log, public.shares, public.notes to authenticated;
-- Doctors and users read results without the owner's id or timestamps: scores, bands and date only.
grant select (id, taken_on, depression_score, depression_band, anxiety_score, anxiety_band,
              stress_score, stress_band) on public.responses to authenticated;
grant insert (response_id, doctor_id) on public.shares to authenticated;
grant update (revoked_at) on public.shares to authenticated;
grant insert (share_id, body) on public.notes to authenticated;

grant select, insert, update, delete on public.profiles, public.doctors, public.approval_log, public.responses,
              public.shares, public.notes, public.professionals to service_role;

revoke execute on function public.handle_new_user() from public, anon, authenticated;
revoke execute on function public.admin_decide_doctor(uuid, text) from public, anon;
grant execute on function public.admin_decide_doctor(uuid, text) to authenticated;

-- ---------------------------------------------------------------------------
-- Row Level Security
-- ---------------------------------------------------------------------------

alter table public.profiles      enable row level security;
alter table public.doctors       enable row level security;
alter table public.approval_log  enable row level security;
alter table public.responses     enable row level security;
alter table public.shares        enable row level security;
alter table public.notes         enable row level security;
alter table public.professionals enable row level security;

create policy professionals_verified_only on public.professionals
  for select to anon, authenticated using (verified);

create policy profiles_own on public.profiles
  for select to authenticated using (id = auth.uid());

create policy doctors_read on public.doctors
  for select to authenticated
  using (id = auth.uid() or status = 'approved' or public.my_role() = 'admin');

create policy approval_log_admin on public.approval_log
  for select to authenticated using (public.my_role() = 'admin');

-- Responses: written only by the backend (service role). Owners read their own; doctors only via an active share.
create policy responses_owner_read on public.responses
  for select to authenticated using (user_id = auth.uid());

create policy responses_doctor_shared on public.responses
  for select to authenticated using (public.doctor_can_read_response(id));

create policy shares_owner_read on public.shares
  for select to authenticated using (user_id = auth.uid());

create policy shares_doctor_read on public.shares
  for select to authenticated
  using (doctor_id = auth.uid() and revoked_at is null and public.is_approved_doctor(auth.uid()));

create policy shares_user_create on public.shares
  for insert to authenticated
  with check (user_id = auth.uid() and revoked_at is null and public.my_role() = 'user'
              and public.is_approved_doctor(doctor_id));

-- Owners may only revoke. A revoked share can never be switched back on.
create policy shares_owner_revoke on public.shares
  for update to authenticated
  using (user_id = auth.uid() and revoked_at is null)
  with check (user_id = auth.uid() and revoked_at is not null);

create policy notes_read on public.notes
  for select to authenticated
  using (public.owns_share(share_id) or (doctor_id = auth.uid() and public.doctor_can_read_share(share_id)));

create policy notes_doctor_create on public.notes
  for insert to authenticated
  with check (doctor_id = auth.uid() and public.doctor_can_read_share(share_id));
