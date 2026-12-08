# Log viewer

A user browses every question, answer, transcript and score in Inspect's web
viewer, served by the `viewer` compose service on this machine only.

## Sub-features

- `viewer-start`: the service starts and serves the UI on loopback.
- `viewer-logs`: it lists the `.eval` logs under `logs/`.
- `viewer-loopback`: the port is not reachable from other machines.

## How to get to it (user POV)

- `docker compose --profile viewer up viewer`, then open http://localhost:7575.

## Driving it with curl

Preconditions:

- `logs/verify-$RID/` holds at least one `.eval` (Dry run).
- Use a spare port so a viewer the user already runs on 7575 is untouched.

- **Start.** Run `VIEWER_PORT=7590 docker compose --profile viewer run -d --service-ports --name verify-viewer-$RID viewer`. `docker ps --filter name=verify-viewer-$RID` shows `127.0.0.1:7590->7575/tcp`.
- **UI.** Run `curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:7590/`. Prints `200` (allow ~5 s after start).
- **Logs listed.** Run `curl -s http://127.0.0.1:7590/api/logs > verify-artifacts/$RID/viewer-api-logs.json`. The JSON `files` list contains paths under `logs/verify-$RID/`.
- **Loopback only.** The port mapping starts with `127.0.0.1:`; the viewer has no login and must not bind the host's public address.
- **Stop.** `cleanup.sh $RID` removes `verify-viewer-$RID`.

## Gotchas

- Inspect refuses to start on 0.0.0.0 without `--unsafe-allow-unauthenticated` and trusted origins; the compose service passes them and derives the origins from `VIEWER_PORT`. A viewer started with another port but no `VIEWER_PORT` rejects browser requests.
- `docker compose run` needs `--service-ports` to publish the port; `up` publishes it by itself.
- A container named `verify-viewer-$RID` left from an aborted run blocks the start; remove it with cleanup.
