#!/usr/bin/env sh
# Downloads an ONNX model and its Hugging Face tokenizer assets into a Semantix package directory.
#
# Example:
#   ./scripts/download-hf-onnx-model.sh \
#     --repo Xenova/all-MiniLM-L6-v2 \
#     --model-file onnx/model.onnx \
#     --out ./models/all-minilm-l6-v2 \
#     --model-id all-minilm-l6-v2 \
#     --decoder embedding-mean-pool
#
# For private or gated repositories, export HF_TOKEN (sent only as an HTTPS Authorization header).

set -eu

REPO=""
MODEL_FILE=""
OUT_DIR=""
MODEL_ID=""
MODEL_VERSION="0.1.0"
DECODER="tensor"
REVISION="main"
NO_TOKENIZER=0
REQUIRE_METADATA=0
FORCE=0
REFRESH_MANIFEST=0
SKIP_GRAPH_INSPECTION=0
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
ADDITIONAL_FILES=""

usage() {
    cat >&2 <<'EOF'
Usage: download-hf-onnx-model.sh --repo <owner/name> --model-file <rel-path> --out <dir> [options]

Options:
  --repo <owner/name>        Hugging Face repository (required)
  --model-file <path>        Relative ONNX file path in repo, e.g. onnx/model.onnx (required)
  --out <dir>                Destination Semantix package directory (required)
  --model-id <id>            Model ID in model.toml (default: basename of --out)
  --model-version <ver>      Model version in model.toml (default: 0.1.0)
  --decoder <name>           Semantix decoder name (default: tensor)
  --revision <rev>           Git branch, tag, or commit SHA (default: main)
  --additional-file <path>   Extra relative file to fetch (repeatable)
  --project-dir <dir>        Semantix Cargo workspace for ONNX graph inspection
  --no-tokenizer             Skip tokenizer.json download
  --require-metadata         Fail if optional config JSON files are absent
  --force                    Overwrite existing files and model.toml
  --refresh-manifest         Regenerate model.toml without re-downloading existing files
  --skip-graph-inspection    Write minimal model.toml without invoking inspect-onnx
EOF
    exit 2
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --repo) REPO="$2"; shift 2 ;;
        --model-file) MODEL_FILE="$2"; shift 2 ;;
        --out) OUT_DIR="$2"; shift 2 ;;
        --model-id) MODEL_ID="$2"; shift 2 ;;
        --model-version) MODEL_VERSION="$2"; shift 2 ;;
        --decoder) DECODER="$2"; shift 2 ;;
        --revision) REVISION="$2"; shift 2 ;;
        --additional-file)
            ADDITIONAL_FILES="${ADDITIONAL_FILES:+$ADDITIONAL_FILES
}$2"
            shift 2
            ;;
        --project-dir) PROJECT_DIR="$2"; shift 2 ;;
        --no-tokenizer) NO_TOKENIZER=1; shift ;;
        --require-metadata) REQUIRE_METADATA=1; shift ;;
        --force) FORCE=1; shift ;;
        --refresh-manifest) REFRESH_MANIFEST=1; shift ;;
        --skip-graph-inspection) SKIP_GRAPH_INSPECTION=1; shift ;;
        -h|--help) usage ;;
        *) echo "Unknown argument: $1" >&2; usage ;;
    esac
done

[ -n "$REPO" ] && [ -n "$MODEL_FILE" ] && [ -n "$OUT_DIR" ] || usage
case "$REPO" in
    */*) ;;
    *) echo "error: --repo must be in owner/name form: $REPO" >&2; exit 1 ;;
esac
case "$REPO" in
    */*/*|*" "*|*"	"*) echo "error: --repo must be in owner/name form: $REPO" >&2; exit 1 ;;
esac

assert_safe_relpath() {
    p="$1"
    case "$p" in
        ""|/*|*\\*|..|../*|*/../*|*/..)
            echo "error: repository file path must be relative and must not contain '..': $p" >&2
            exit 1
            ;;
    esac
}

toml_escape() {
    printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'
}

assert_safe_relpath "$MODEL_FILE"
if [ -n "$ADDITIONAL_FILES" ]; then
    printf '%s\n' "$ADDITIONAL_FILES" | while IFS= read -r extra; do
        [ -z "$extra" ] || assert_safe_relpath "$extra"
    done
fi

mkdir -p "$OUT_DIR"
PACKAGE_ROOT=$(CDPATH= cd -- "$OUT_DIR" && pwd)
if [ -z "$MODEL_ID" ]; then
    MODEL_ID=$(basename "$PACKAGE_ROOT")
fi

fetch_file() {
    rel="$1"
    required="$2"
    assert_safe_relpath "$rel"
    dest="$PACKAGE_ROOT/$rel"
    if [ -f "$dest" ] && [ "$FORCE" -eq 0 ]; then
        echo "Keeping existing $rel"
        return 0
    fi
    mkdir -p "$(dirname "$dest")"
    url="https://huggingface.co/$REPO/resolve/$REVISION/$rel"
    tmp="$dest.partial.$$"
    rm -f "$tmp"
    if [ -n "${HF_TOKEN:-}" ]; then
        if ! curl -fsSL --max-redirs 10 -H "Authorization: Bearer $HF_TOKEN" -o "$tmp" "$url" 2>/dev/null; then
            rm -f "$tmp"
            if [ "$required" -eq 1 ]; then
                echo "error: failed to download required file $rel from $REPO@$REVISION" >&2
                exit 1
            fi
            echo "warning: optional file '$rel' was not downloaded" >&2
            return 0
        fi
    else
        if ! curl -fsSL --max-redirs 10 -o "$tmp" "$url" 2>/dev/null; then
            rm -f "$tmp"
            if [ "$required" -eq 1 ]; then
                echo "error: failed to download required file $rel from $REPO@$REVISION" >&2
                exit 1
            fi
            echo "warning: optional file '$rel' was not downloaded" >&2
            return 0
        fi
    fi
    if [ ! -s "$tmp" ]; then
        rm -f "$tmp"
        echo "error: downloaded file is empty: $rel" >&2
        exit 1
    fi
    mv -f "$tmp" "$dest"
    echo "Downloaded $rel"
}

fetch_file "$MODEL_FILE" 1
if [ -n "$ADDITIONAL_FILES" ]; then
    printf '%s\n' "$ADDITIONAL_FILES" | while IFS= read -r extra; do
        [ -z "$extra" ] || fetch_file "$extra" 1
    done
fi
if [ "$NO_TOKENIZER" -eq 0 ]; then
    fetch_file "tokenizer.json" 1
fi
for meta in config.json tokenizer_config.json special_tokens_map.json; do
    fetch_file "$meta" "$REQUIRE_METADATA"
done

MANIFEST_PATH="$PACKAGE_ROOT/model.toml"
if [ -f "$MANIFEST_PATH" ] && [ "$FORCE" -eq 0 ] && [ "$REFRESH_MANIFEST" -eq 0 ]; then
    echo "Keeping existing model.toml"
else
    ADAPTER="hf-tokenizer"
    if [ "$NO_TOKENIZER" -eq 1 ]; then
        ADAPTER="raw"
    fi
    CONTRACT_JSON=""
    if [ "$SKIP_GRAPH_INSPECTION" -eq 0 ] && command -v cargo >/dev/null 2>&1 && [ -f "$PROJECT_DIR/Cargo.toml" ]; then
        CONTRACT_JSON=$( (cd "$PROJECT_DIR" && cargo run --quiet -p semantix-cli -- inspect-onnx "$PACKAGE_ROOT/$MODEL_FILE" 2>/dev/null) || true )
    fi
    {
        printf 'adapter = "%s"\n' "$(toml_escape "$ADAPTER")"
        printf 'decoder = "%s"\n\n' "$(toml_escape "$DECODER")"
        printf '[model]\n'
        printf 'id = "%s"\n' "$(toml_escape "$MODEL_ID")"
        printf 'version = "%s"\n' "$(toml_escape "$MODEL_VERSION")"
        printf 'path = "%s"\n' "$(toml_escape "$MODEL_FILE")"
        printf 'format = "onnx"\n'
        if [ -n "$CONTRACT_JSON" ] && command -v python3 >/dev/null 2>&1; then
            CONTRACT_JSON="$CONTRACT_JSON" python3 - <<'PY'
import json, os

data = json.loads(os.environ["CONTRACT_JSON"])
def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')

for section in ("inputs", "outputs"):
    for item in data.get(section, []):
        print()
        print(f"[[{section}]]")
        print(f'name = "{esc(item["name"])}"')
        shape = item.get("shape") or []
        if shape and all(dim is not None for dim in shape):
            print("shape = [" + ", ".join(str(d) for d in shape) + "]")
PY
        fi
    } > "$MANIFEST_PATH"
    if [ -n "$CONTRACT_JSON" ]; then
        echo "Wrote model.toml with ONNX graph I/O declarations"
    else
        echo "Wrote minimal model.toml (run 'semantix inspect-onnx' to add [[inputs]] and [[outputs]])"
    fi
fi
