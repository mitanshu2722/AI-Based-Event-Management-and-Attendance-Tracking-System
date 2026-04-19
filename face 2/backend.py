from flask import Flask, request, jsonify, render_template, redirect, url_for, session, send_from_directory
import os
from pymongo import MongoClient
import face_recognition
import numpy as np
from werkzeug.utils import secure_filename
from flask import Response, stream_with_context
import cv2
import numpy as np
import cv2
import numpy as np

app = Flask(__name__)
app.secret_key = 'your_secret_key'
app.config['UPLOAD_FOLDER'] = 'face/uploads/'


client = MongoClient('mongodb://localhost:27017/')
db = client['face_recognition_db']


import os


UPLOAD_FOLDER = os.path.join(os.getcwd(), 'face', 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)


from flask import send_from_directory


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


db.users.create_index("username", unique=True)


@app.route('/')
def home():
    return render_template('home.html', logged_in='username' in session)


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = db.users.find_one({'username': username, 'password': password})
        if user:
            session['username'] = username
            return redirect(url_for('home'))
        return "Invalid credentials, try again."
    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if db.users.find_one({'username': username}):
            return "Username already exists!"
        db.users.insert_one({'username': username, 'password': password})
        return redirect(url_for('login'))
    return render_template('register.html')


@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('home'))


@app.route('/create_event', methods=['GET'])
def create_event_form():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('create_event.html')


@app.route('/submit_event', methods=['POST'])
def submit_event():
    if 'username' not in session:
        return jsonify({'error': 'Unauthorized access'}), 401

    event_name = request.form['event_name']
    event_time = request.form['event_time']
    total_people = request.form['total_people']
    creator = session['username']  

    db.events.insert_one({
        'event_name': event_name,
        'event_time': event_time,
        'total_people': total_people,
        'creator': creator 
    })
    return redirect(url_for('events'))


@app.route('/events')
def events():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    user_events = list(db.events.find({'creator': session['username']}, {'_id': 0}))
    return render_template('events.html', events=user_events)


@app.route('/register_attendee', methods=['GET', 'POST'])
def register_attendee():
    if 'username' not in session:
        return redirect(url_for('login'))

    if request.method == 'POST':
        name = request.form['name']
        gender = request.form['gender']
        phone = request.form['phone']
        event = request.form['event']
        image = request.files['image']

        if image.filename == '':
            return "No image selected!", 400  

        filename = secure_filename(image.filename)
        image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        
        try:
            image.save(image_path)
        except Exception as e:
            return f"Error saving image: {e}"

        encoding = get_face_encoding(image_path)
        if encoding is None:
            return jsonify({'error': 'No face detected'})

        attendee = {
            'name': name,
            'gender': gender,
            'phone': phone,
            'event': event,
            'image': filename, 
            'encoding': encoding.tolist(),
            'status': 'Absent' 
        }
        db.attendees.insert_one(attendee)
        return redirect(url_for('events'))

    event_name = request.args.get('event')
    return render_template('register_attendee.html', event_name=event_name)



def get_face_encoding(image_path):
    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)
    return encodings[0] if encodings else None

@app.route('/view_attendees')
def view_attendees():
    if 'username' not in session:
        return redirect(url_for('login'))

    event_name = request.args.get('event')  
    if not event_name:
        return "Event not found!", 400

    
    attendees = list(db.attendees.find({'event': event_name}, {'name': 1, 'gender': 1, 'phone': 1, 'image': 1, 'status': 1, '_id': 0}))

    if not attendees:
        return "No attendees registered for this event.", 404

    return render_template('view_attendees.html', attendees=attendees, event_name=event_name)


@app.route('/take_attendance')
def take_attendance():
    if 'username' not in session:
        return redirect(url_for('login'))

    event_name = request.args.get('event_name')
    return render_template('take_attendance.html', event_name=event_name)

def generate_live_frames(event_name):
    known_faces = {}
    known_ids = {}

    
    attendees = list(db.attendees.find({'event': event_name}))
    for attendee in attendees:
        known_faces[attendee['name']] = np.array(attendee['encoding'])
        known_ids[attendee['name']] = attendee['_id']

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    while True:
        success, frame = cap.read()
        if not success:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

        for face_encoding, (top, right, bottom, left) in zip(face_encodings, face_locations):
            label = "Unknown"
            match_found = False

            for name, known_encoding in known_faces.items():
                match = face_recognition.compare_faces([known_encoding], face_encoding, tolerance=0.4)[0]
                if match:
                    match_found = True
                    label = name
                    
                    db.attendees.update_one(
                        {'_id': known_ids[name], 'event': event_name},
                        {'$set': {'status': 'Present', 'checkbox': True}}
                    )
                    break

            
            color = (0, 255, 0) if match_found else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()

@app.route('/video_feed')
def video_feed():
    event_name = request.args.get('event_name')
    return Response(generate_live_frames(event_name), mimetype='multipart/x-mixed-replace; boundary=frame')



@app.route('/view_attendance/<event_name>')
def view_attendance(event_name):
    if 'username' not in session:
        return redirect(url_for('login'))

    
    attendees = list(db.attendees.find({'event': event_name}, {'name': 1, 'status': 1, '_id': 0}))

    if not attendees:
        return "No attendees found for this event!", 404  

    return render_template('view_attendance.html', attendees=attendees, event_name=event_name)

@app.route('/data_analyst')
def data_analyst():
    if 'username' not in session:
        return redirect(url_for('login'))

    events = list(db.events.find({'creator': session['username']}))
    event_data = []
    gender_data = []

    for event in events:
        event_name = event['event_name']
        attendees = list(db.attendees.find({'event': event_name}))

        total = len(attendees)
        present = sum(1 for a in attendees if a.get('status') == 'Present')
        absent = total - present

        male = sum(1 for a in attendees if a.get('gender', '').lower() == 'male')
        female = sum(1 for a in attendees if a.get('gender', '').lower() == 'female')

        event_data.append({
            'event_name': event_name,
            'total': total,
            'present': present,
            'absent': absent
        })

        gender_data.append({
            'event_name': event_name,
            'male': male,
            'female': female
        })

    return render_template('data_analyst.html', event_data=event_data, gender_data=gender_data)




if __name__ == '__main__':
    if not os.path.exists('uploads'):
        os.makedirs('uploads')
    app.run(debug=True)
