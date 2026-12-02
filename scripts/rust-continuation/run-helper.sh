#!/bin/sh
set -eu
profile=$(CDPATH='' cd "$(dirname "$0")" && pwd)
exec /usr/bin/env -i HOME="$HOME" PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin "$profile/runtime.sh" "$@"
