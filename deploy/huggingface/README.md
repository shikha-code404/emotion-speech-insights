---
title: Voice and Wellbeing Check API
emoji: 🎙️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

Backend API for the Voice & Wellbeing Check demo: vocal emotion in a short clip
(acted-speech model, not a diagnosis) and DASS-21 self-report questionnaire scoring
(a self-report screening result, not a diagnosis). Audio and answers are not stored; questionnaire scores are
saved only if a logged-in user chooses to share them.

Optional professional support: set variables `SUPABASE_URL` and `SUPABASE_ANON_KEY`, and the secret
`SUPABASE_SERVICE_ROLE_KEY` (as a Space Secret, never a Variable). See `supabase/README.md` in the source.

Source: https://github.com/shikha-code404/emotion-speech-insights
