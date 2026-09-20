#!/bin/bash
set -eo pipefail
shopt -s nullglob

export OVERPASS_MAX_TIMEOUT=${OVERPASS_MAX_TIMEOUT:-1000s}

unset OVERPASS_ALLOW_DUPLICATE_QUERIES

echo "OverpassNL paper dump for EX / EXSOFT"

if [[ -d /db/db ]] && [[ ! -f /db/init_done ]]; then
  touch /db/init_done
  echo "Created /db/init_done (existing paper DB)"
fi

# shellcheck disable=SC2016
envsubst '${OVERPASS_MAX_TIMEOUT}' </etc/nginx/nginx.conf.template >/etc/nginx/nginx.conf
rm -f /etc/nginx/conf.d/default.conf

echo "Starting supervisord"
exec /usr/bin/supervisord -c /etc/supervisor/conf.d/supervisord.conf