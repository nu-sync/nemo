#!/bin/sh
# Run the worktree build directly. Never install it or change the login app.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
export NEMO_APP_PATH="$root/dist/preview/Nemo.app"
export NEMO_DATA_DIR="$root/artifacts/timed"
unset NEMO_RUNTIME
nemo="$NEMO_APP_PATH/Contents/MacOS/nemo"

mkdir -p "$NEMO_DATA_DIR"
if [ ! -e "$NEMO_DATA_DIR/models" ] && [ ! -L "$NEMO_DATA_DIR/models" ]; then
    ln -s "$HOME/Library/Application Support/Nemo/models" "$NEMO_DATA_DIR/models"
fi
if [ "$#" -eq 0 ]; then
    if NEMO_DATA_DIR="$root/artifacts/demo" "$nemo" identity >/dev/null 2>&1 || "$nemo" identity >/dev/null 2>&1; then
        echo "A prototype is already running. Quit it from the Nemo menu or press Ctrl-C in its terminal first." >&2
        exit 1
    fi
    if env -u NEMO_DATA_DIR -u NEMO_APP_PATH "$nemo" identity >/dev/null 2>&1; then
        echo "Quit your regular Nemo from its menu first so only one app handles Right Option. Then run this command again." >&2
        exit 1
    fi
    mkdir -p "$NEMO_DATA_DIR"
    if [ ! -f "$NEMO_DATA_DIR/config.toml" ]; then
        (umask 077; set -C; cat > "$NEMO_DATA_DIR/config.toml" <<'CONFIG'
backend = "mlx-audio"
nemo_fast = true
preload_model = true
max_recording_seconds = 1000
hotkey = "RightOption"
paste = true
CONFIG
        )
    fi
    echo "Nemo preview is starting. Focus a text field, tap Right Option to start, then tap again to paste."
    echo "Leave this terminal open. Press Ctrl-C or quit from the Nemo menu when done."
    echo "For the click-only terminal demo, use --once."
    exec "$nemo" run
fi

case "$1" in
    --once) shift ;;
    --sample)
        shift
        mkdir -p "$NEMO_DATA_DIR"
        sample="$NEMO_DATA_DIR/garden.wav"
        if [ ! -f "$sample" ]; then
            afconvert "$root/benchmarks/speech/audio/010s-garden.flac" "$sample" -f WAVE -d LEI16@48000 -c 1
        fi
        set -- --wav "$sample" "$@"
        ;;
esac
exec "$nemo" preview-dictation "$@"
