#!/bin/bash
set -eo pipefail
shopt -s nullglob

export OVERPASS_MAX_TIMEOUT=${OVERPASS_MAX_TIMEOUT:-1000s}

echo "OverpassNL paper dump — frozen OSM for EX / EXSOFT"
envsubst '${OVERPASS_MAX_TIMEOUT}' </etc/nginx/nginx.conf >/tmp/nginx.conf || true

echo "Starting supervisord"
exec /usr/bin/supervisord -c /etc/supervisor/conf.d/supervisord.conf
