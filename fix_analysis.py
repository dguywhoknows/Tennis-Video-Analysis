from app import create_app, db
from app.models import VideoAnalysis

app = create_app()
app.app_context().push()

# Get analysis 58 and update its filename to point to an existing file
analysis = VideoAnalysis.query.get(58)
if analysis:
    # Update to point to an existing file
    analysis.filename = '20250813_182109_20250813-1947-24.7726942.mp4'
    db.session.commit()
    print(f'Updated analysis 58 filename to: {analysis.filename}')
else:
    print('Analysis 58 not found')
