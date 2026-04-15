"""Flask application factory."""

import os
import sys
from pathlib import Path
from flask import Flask
from flask_cors import CORS
from flask_socketio import SocketIO

sys.path.insert(0, str(Path(__file__).parent.parent))

socketio = SocketIO(cors_allowed_origins="*")


def create_app(config=None):
    app = Flask(__name__)
    app.config['SECRET_KEY'] = os.getenv('FLASK_SECRET_KEY', 'dev-key')
    app.config['DEBUG'] = os.getenv('FLASK_DEBUG', 'true').lower() == 'true'

    if config:
        app.config.update(config)

    CORS(app)
    socketio.init_app(app)

    from web.routes import main_bp, api_bp
    app.register_blueprint(main_bp)
    app.register_blueprint(api_bp, url_prefix='/api')

    @app.errorhandler(404)
    def not_found(e):
        return app.send_static_file('404.html') if Path(app.static_folder, '404.html').exists() else ('Not Found', 404)

    return app
