# JugnuCraft form monitor

Sends one clearly labelled test enquiry to https://www.jugnucraft.com/get-started every hour
and posts a daily summary (about 9:07 am IST) to a GitHub issue named "JugnuCraft form monitor".

- `submitted`: the site accepted the entry.
- `blocked`: the site's bot check appeared. The monitor stops there and never tries to pass it.
- `failed`: the page or form did not work. Loading is retried up to 3 times; a sent form is never resent.

Requests to the site carry the header `X-Form-Monitor: jugnucraft-form-monitor`.

Optional repository secrets: `FORM_TEST_EMAIL` and `FORM_TEST_PHONE`, for contact details you control.
Without them the email is an unreachable `@example.com` address and the phone is left blank.

Try it without submitting: `npm install && node submit.js --dry-run`

GitHub runs schedules only from the default branch, may delay or skip runs, and turns schedules
off in public repositories after 60 days without activity.
