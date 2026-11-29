# Professional support: Supabase setup and testing

Optional feature: a directory of verified professionals, accounts, consent-based sharing of DASS-21 screening
results, a professional dashboard and admin approval. Without the environment variables, both checks and the help
page's helplines work as before; accounts and sharing are hidden or answer `accounts_not_configured`.

| File | What it is |
|---|---|
| `migrations/0001_professional_support.sql` | tables, privileges and Row Level Security. **Run on the real project.** |
| `seed.sql` | sample directory rows, each named "Sample profile, not a real doctor". **Development only.** |
| `local/` | a local stand-in for testing without Docker. **Never deploy.** |

## Setting up a real project

1. Create a free project at supabase.com (choose a region near your users, e.g. Mumbai).
2. SQL Editor: paste and run `migrations/0001_professional_support.sql` once. Do **not** run `seed.sql` on the live
   project.
3. Authentication settings: keep **Confirm email** on, set **Site URL** to your website address, and set the minimum
   password length to 8 or more.
4. Project Settings → API: copy the project URL, the anon (publishable) key and the service role (secret) key.
5. Backend (Hugging Face Space): `SUPABASE_URL` and `SUPABASE_ANON_KEY` as variables,
   `SUPABASE_SERVICE_ROLE_KEY` as a **Secret**.
6. Website (Vercel): `VITE_SUPABASE_URL` and `VITE_SUPABASE_ANON_KEY`, then redeploy. Never add the service role
   key here; the build refuses it.
7. Make the first administrator: create a normal account on the website, then run in the SQL Editor:
   ```sql
   update public.profiles set role = 'admin'
   where id = (select id from auth.users where email = 'you@example.com');
   ```
8. Add directory entries in the Table Editor (`professionals`). Set `verified = true` only after checking the
   registration on the NMC register or with the RCI.

## Who can do what (enforced in the database and again in the backend)

| | Anonymous | User | Professional (pending/rejected) | Professional (approved) | Admin |
|---|---|---|---|---|---|
| Verified directory rows | read | read | read | read | read |
| Own shared results | – | read | – | – | – |
| Share / revoke | – | own results | – | – | – |
| Results shared with them, not revoked | – | – | none | read | – |
| Notes | – | read on own shares | – | add and read on active shares | – |
| Approve or reject professionals | – | – | – | – | yes, logged |

Results are written only by the backend, from a server-signed copy of the scores, and only when the user shares.

## Testing locally

`local/local_supabase.py` starts a **real PostgreSQL 17** server, applies a small shim (roles, `auth.uid()`,
Supabase's default grants), the real migration and the seed, and imitates the few Auth and REST endpoints used here.
Row Level Security is therefore enforced by PostgreSQL; the HTTP layer is **not** Supabase's, so check the flow once
on a real project too.

```powershell
cd supabase/local; npm install; cd ../..           # downloads PostgreSQL binaries (Windows x64)
pip install -r backend/requirements.txt
python -m pytest backend/tests/test_sharing.py     # access control, revocation, approval, deletion, logging
cd frontend; npm run e2e:sharing                   # browser flow; set SHOTS_DIR to save screenshots
```

On macOS or Linux, change the package in `local/package.json` to your platform, or set `PG_BIN` to a PostgreSQL
`bin` folder.

To click through it by hand: run `python supabase/local/local_supabase.py --seed`, copy the three printed values
into the backend's environment, and put the URL and anon key into `frontend/.env.local` as `VITE_SUPABASE_URL` and
`VITE_SUPABASE_ANON_KEY`.

## Known limits

- No rate limiting on this API; Supabase limits sign-in attempts on its side.
- Registration checks are manual. Approval means an administrator looked, nothing more.
- Revoking stops further access but cannot undo what a professional has already seen.
- Professionals are not notified of new shares, and nobody is expected to respond urgently. The app says so and
  shows helplines.
- Database administrators of the Supabase project can read stored data.
