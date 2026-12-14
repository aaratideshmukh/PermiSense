"""WSGI entry point for gunicorn: `gunicorn permisense.wsgi:app`."""

from .app import create_app

app = create_app()
