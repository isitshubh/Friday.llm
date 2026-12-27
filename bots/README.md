# FRIDAY bots

Reusable bots live here as JSON files and are managed from chat with `/bot`
commands or by FRIDAY itself with the `bot_*` tools.

- `classic/` — on-demand behavior roles: `/bot new classic helper :: <instructions>`, then `/bot run helper <task>`.
- `automation/` — scheduled bots: `/bot new automation ticker every 60 :: <instructions>`, run by the TUI every N minutes (`/bot schedule ticker 30`, `0` = manual).

List with `/bots`, inspect with `/bot show <name>`, delete with `/bot delete <name>`.
Names are slugified (`My Helper` -> `my-helper.json`).
