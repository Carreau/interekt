#!/bin/bash
# Start the refactored version of Interekt (Model-View-Controller)

cd "$(dirname "$0")" && python ./interekt_app.py "$@"
