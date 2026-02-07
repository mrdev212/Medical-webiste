const express = require('express');
const mongoose = require('mongoose');
const cors = require('cors');
const dotenv = require('dotenv');

dotenv.config();

const app = express();
app.use(cors()); // Allow all origins for simplicity
app.use(express.json());

const mongoURI = process.env.MONGO_URI || 'mongodb://localhost:27017/patient-monitoring';

mongoose.connect(mongoURI)
.then(() => console.log('Connected to MongoDB (local)'))
.catch(err => console.error('MongoDB connection error:', err));

const patientSchema = new mongoose.Schema({
    patientId: { type: String, required: true, unique: true },
    assessments: [{
        id: Number,
        title: String,
        timestamp: String,
        completed: Boolean,
        symptoms: {
            temperature: Number,
            cough: Boolean,
            breathingDifficulty: Boolean,
            heartRate: Number,
            oxygenLevel: Number,
            notes: String,
        },
        feedback: { type: String, default: '' },
    }],
    badges: [{ type: String, default: [] }],
});

const notificationSchema = new mongoose.Schema({
    patientId: { type: String, required: true },
    message: { type: String, required: true },
    timestamp: { type: Date, default: Date.now },
});

const Patient = mongoose.model('Patient', patientSchema);
const Notification = mongoose.model('Notification', notificationSchema);

// Existing Endpoints
app.get('/patients', async (req, res) => {
    try {
        const patients = await Patient.find();
        res.json(patients);
    } catch (err) {
        res.status(500).json({ error: 'Server error' });
    }
});

app.post('/patients', async (req, res) => {
    try {
        const patient = new Patient(req.body);
        await patient.save();
        res.status(201).json(patient);
    } catch (err) {
        res.status(500).json({ error: 'Server error' });
    }
});

app.post('/patients/:patientId/assessments', async (req, res) => {
    try {
        const { patientId } = req.params;
        const assessment = req.body;
        const patient = await Patient.findOne({ patientId });
        if (!patient) return res.status(404).json({ error: 'Patient not found' });
        
        patient.assessments.push(assessment);
        await patient.save();
        res.status(201).json(patient);
    } catch (err) {
        res.status(500).json({ error: 'Server error' });
    }
});

app.put('/patients/:patientId/assessments/:assessmentId', async (req, res) => {
    try {
        const { patientId, assessmentId } = req.params;
        const { completed } = req.body;
        const patient = await Patient.findOne({ patientId });
        if (!patient) return res.status(404).json({ error: 'Patient not found' });
        
        const assessment = patient.assessments.find(a => a.id === Number(assessmentId));
        if (!assessment) return res.status(404).json({ error: 'Assessment not found' });
        
        assessment.completed = completed;
        await patient.save();
        res.json(patient);
    } catch (err) {
        res.status(500).json({ error: 'Server error' });
    }
});

app.get('/patients/:patientId/reminder-schedule', async (req, res) => {
    try {
        const { patientId } = req.params;
        const patient = await Patient.findOne({ patientId });
        if (!patient) return res.status(404).json({ error: 'Patient not found' });
        
        const recentAssessments = patient.assessments.slice(-5);
        const adherenceRate = recentAssessments.length
            ? recentAssessments.filter(a => a.completed).length / recentAssessments.length
            : 0;
            
        let frequency;
        let intervalHours;
        
        if (adherenceRate < 0.5) {
            frequency = 'twice-daily';
            intervalHours = 12;
        } else if (adherenceRate < 0.8) {
            frequency = 'daily';
            intervalHours = 24;
        } else {
            frequency = 'every-other-day';
            intervalHours = 48;
        }
        
        const lastAssessmentTime = recentAssessments.length
            ? new Date(recentAssessments[recentAssessments.length - 1].timestamp)
            : new Date();
            
        const nextReminderTime = new Date(
            Math.max(lastAssessmentTime.getTime(), Date.now()) + intervalHours * 60 * 60 * 1000
        ).toISOString();
        
        res.json({
            patientId,
            adherenceRate,
            frequency,
            nextReminder: nextReminderTime,
        });
    } catch (err) {
        res.status(500).json({ error: 'Server error' });
    }
});

app.post('/patients/:patientId/badges', async (req, res) => {
    try {
        const { patientId } = req.params;
        const { badge } = req.body;
        const patient = await Patient.findOne({ patientId });
        if (!patient) return res.status(404).json({ error: 'Patient not found' });
        
        if (!patient.badges.includes(badge)) {
            patient.badges.push(badge);
            await patient.save();
        }
        res.json(patient);
    } catch (err) {
        res.status(500).json({ error: 'Server error' });
    }
});

app.put('/patients/:patientId/assessments/:assessmentId/feedback', async (req, res) => {
    try {
        const { patientId, assessmentId } = req.params;
        const { feedback } = req.body;
        const patient = await Patient.findOne({ patientId });
        if (!patient) return res.status(404).json({ error: 'Patient not found' });
        
        const assessment = patient.assessments.find(a => a.id === Number(assessmentId));
        if (!assessment) return res.status(404).json({ error: 'Assessment not found' });
        
        assessment.feedback = feedback;
        await patient.save();
        res.json(patient);
    } catch (err) {
        res.status(500).json({ error: 'Server error' });
    }
});

// New Endpoint: Log Notification
app.post('/notifications', async (req, res) => {
    try {
        const { patientId, message } = req.body;
        const notification = new Notification({ patientId, message });
        await notification.save();
        res.status(201).json(notification);
    } catch (err) {
        res.status(500).json({ error: 'Server error' });
    }
});

app.get('/notifications', async (req, res) => {
    try {
        const notifications = await Notification.find().sort({ timestamp: -1 }).limit(10);
        res.json(notifications);
    } catch (err) {
        res.status(500).json({ error: 'Server error' });
    }
});

const PORT = 5000;
app.listen(PORT, () => console.log(`Server running on port ${PORT}`));
