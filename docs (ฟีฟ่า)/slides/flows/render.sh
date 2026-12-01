#!/usr/bin/env bash
# Render the slide flow diagrams (Mermaid + Lucide icons) to PNG. Run from the repo root:
#   bash "docs (ฟีฟ่า)/slides/flows/render.sh"
# Needs Node and a local Chrome. Icons come from the @iconify-json/lucide pack (ISC licence).
set -euo pipefail
export PUPPETEER_SKIP_DOWNLOAD=1
cd "$(dirname "$0")"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
printf '{"executablePath":"%s","args":["--no-sandbox"]}' "$CHROME" > /tmp/mmd_puppeteer.json
MMDC="npx -y @mermaid-js/mermaid-cli@11.16.0"
$MMDC -i system.mmd -o ../img/flow_system.png -c config_lr.json -p /tmp/mmd_puppeteer.json -s 2 -b "#fcfcfd" --iconPacks @iconify-json/lucide
$MMDC -i model.mmd  -o ../img/flow_model.png  -c config_lr.json -p /tmp/mmd_puppeteer.json -s 2 -b "#fcfcfd" --iconPacks @iconify-json/lucide
