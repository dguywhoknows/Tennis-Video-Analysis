from app import create_app

app = create_app()

if __name__ == '__main__':
    print("=== STARTING FLASK APP ===")
    # Run a single-process server (no reloader) for clean console logs
    app.run(debug=False, host='127.0.0.1', port=5000, use_reloader=False)