#!/usr/bin/env bash

# Start Gunicorn with 4 workers, binding to 0.0.0.0 on port $PORT
gunicorn --workers 4 --bind 0.0.0.0:$PORT app:app