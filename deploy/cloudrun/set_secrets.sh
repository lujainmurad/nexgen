#!/bin/bash
# Stores the Gemini key and the site password in Google Secret Manager. Typed input is not shown or saved anywhere else.
export CLOUDSDK_PYTHON=${CLOUDSDK_PYTHON:-/usr/local/opt/python@3.12/bin/python3.12}
G=${GCLOUD:-/usr/local/share/google-cloud-sdk/bin/gcloud}
put() {   # put NAME VALUE: create the secret, or add a new version if it exists
  if $G secrets describe "$1" >/dev/null 2>&1; then printf "%s" "$2" | $G secrets versions add "$1" --data-file=- >/dev/null
  else printf "%s" "$2" | $G secrets create "$1" --data-file=- --replication-policy=automatic >/dev/null; fi && echo "saved $1"
}
read -rsp "Gemini API key (paste, then Enter): " KEY; echo
read -rsp "Choose a password for the website: " PW; echo
put gemini-api-key "$KEY"
put nexgen-app-password "$PW"
unset KEY PW
