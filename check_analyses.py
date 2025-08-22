from app import create_app, db
from app.models import VideoAnalysis
import os

app = create_app()
app.app_context().push()

analyses = VideoAnalysis.query.filter_by(analysis_status='completed').all()
print('Completed analyses:')

for a in analyses[-5:]:
    file_path = os.path.join('static/uploads', a.filename)
    exists = os.path.exists(file_path)
    print(f'ID: {a.id}, filename: {a.filename}, exists: {exists}')
