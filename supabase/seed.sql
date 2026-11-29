-- DEVELOPMENT ONLY. Do not run this on the live project.
-- Every row is an obvious placeholder: no real or realistic-sounding people.

insert into public.professionals
  (id, name, profession, registration_body, registration_number, city, languages, contact_url, verified)
values
  ('00000000-0000-4000-8000-000000000001', 'Sample profile, not a real doctor (A)', 'Psychiatrist',
   'NMC', 'SAMPLE-0001', 'Sample City', '{English,Hindi}', 'https://example.com/sample-profile-a', true),
  ('00000000-0000-4000-8000-000000000002', 'Sample profile, not a real doctor (B)', 'Clinical Psychologist',
   'RCI', 'SAMPLE-0002', 'Sample City', '{English,Marathi}', 'https://example.com/sample-profile-b', true),
  ('00000000-0000-4000-8000-000000000003', 'Sample profile, not a real doctor (C)', 'Counsellor',
   'RCI', 'SAMPLE-0003', 'Sample Town', '{Hindi}', 'https://example.com/sample-profile-c', true),
  -- Deliberately unverified: it must never appear on the website.
  ('00000000-0000-4000-8000-000000000004', 'Sample profile, not a real doctor (UNVERIFIED)', 'Counsellor',
   'RCI', 'SAMPLE-0004', 'Sample Town', '{English}', 'https://example.com/sample-profile-unverified', false)
on conflict (id) do nothing;
