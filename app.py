
from flask import Flask, jsonify
from config import Config


def create_app(test_config=None):
    app = Flask(__name__)

    # Load application configuration
    app.config.from_object(Config)

    if test_config:
        app.config.update(test_config)

    # Application health-check endpoint
    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({
            "status": "ok",
            "application": "GraphCart AI",
            "message": "Application is running successfully!"
        }), 200

    return app


if __name__ == "__main__":
    app = create_app()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
