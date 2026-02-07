import React, { useState, useEffect } from 'react';
import {
  Bell,
  Calendar,
  Clock,
  User,
  Plus,
  Check,
  Thermometer,
  Stethoscope,
  Activity,
  Heart,
  TrendingUp,
  TrendingDown,
  AlertTriangle,
  X,
  BarChart2,
  Download,
} from 'lucide-react';
import * as tf from '@tensorflow/tfjs';
import { Line } from 'react-chartjs-2';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend,
} from 'chart.js';
import jsPDF from 'jspdf';

// Register Chart.js components
ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Title, Tooltip, Legend);

type PatientStatus = 'Improving' | 'Stable' | 'Needs Attention' | 'Critical';

type Reminder = {
  id: number;
  title: string;
  timestamp: string;
  completed: boolean;
  patientId: string;
  symptoms: {
    temperature: number;
    cough: boolean;
    breathingDifficulty: boolean;
    heartRate: number;
    oxygenLevel: number;
    notes: string;
  };
  feedback?: string;
};

type PatientRecord = {
  patientId: string;
  assessments: Reminder[];
  badges?: string[];
};

type ReminderSchedule = {
  patientId: string;
  adherenceRate: number;
  frequency: string;
  nextReminder: string;
};

type Notification = {
  id: number;
  patientId: string;
  message: string;
};

function calculatePatientStatus(symptoms: Reminder['symptoms']): PatientStatus {
  let riskScore = 0;
  if (symptoms.temperature > 38.5) riskScore += 3;
  else if (symptoms.temperature > 37.5) riskScore += 1;

  if (symptoms.heartRate > 100) riskScore += 2;
  else if (symptoms.heartRate < 60) riskScore += 2;

  if (symptoms.oxygenLevel < 92) riskScore += 3;
  else if (symptoms.oxygenLevel < 95) riskScore += 1;

  if (symptoms.breathingDifficulty) riskScore += 3;
  if (symptoms.cough) riskScore += 1;

  if (riskScore >= 6) return 'Critical';
  if (riskScore >= 4) return 'Needs Attention';
  if (riskScore >= 2) return 'Stable';
  return 'Improving';
}

function getStatusColor(status: PatientStatus): string {
  switch (status) {
    case 'Improving': return 'text-green-500';
    case 'Stable': return 'text-blue-500';
    case 'Needs Attention': return 'text-orange-500';
    case 'Critical': return 'text-red-500';
    default: return 'text-gray-500';
  }
}

function getStatusIcon(status: PatientStatus) {
  switch (status) {
    case 'Improving': return <TrendingUp className="text-green-500" />;
    case 'Stable': return <Activity className="text-blue-500" />;
    case 'Needs Attention': return <AlertTriangle className="text-orange-500" />;
    case 'Critical': return <AlertTriangle className="text-red-500" />;
    default: return null;
  }
}

function createLSTMModel(): tf.Sequential {
  const model = tf.sequential();
  model.add(tf.layers.lstm({ units: 32, inputShape: [5, 6], returnSequences: false }));
  model.add(tf.layers.dense({ units: 4, activation: 'softmax' }));
  model.compile({ optimizer: 'adam', loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
  return model;
}

function prepareTrainingData(records: PatientRecord[]): { xs: tf.Tensor3D; ys: tf.Tensor2D } {
  const sequences: number[][][] = [];
  const labels: number[] = [];
  const statusToIndex: Record<PatientStatus, number> = { Improving: 0, Stable: 1, 'Needs Attention': 2, Critical: 3 };

  records.forEach(record => {
    const assessments = record.assessments;
    for (let i = 0; i < assessments.length - 5; i++) {
      const sequence = assessments.slice(i, i + 5).map(a => [
        (a.symptoms.temperature - 36) / 4,
        (a.symptoms.heartRate - 60) / 60,
        (a.symptoms.oxygenLevel - 80) / 20,
        a.symptoms.cough ? 1 : 0,
        a.symptoms.breathingDifficulty ? 1 : 0,
        (new Date(a.timestamp).getTime() - new Date('2024-03-20T09:00:00Z').getTime()) / (5 * 12 * 60 * 60 * 1000),
      ]);
      const nextStatus = calculatePatientStatus(assessments[i + 5].symptoms);
      sequences.push(sequence);
      labels.push(statusToIndex[nextStatus]);
    }
  });

  return {
    xs: tf.tensor3d(sequences),
    ys: tf.oneHot(tf.tensor1d(labels, 'int32'), 4) as tf.Tensor2D,
  };
}

function predictStatus(model: tf.Sequential, assessments: Reminder[]): PatientStatus | null {
  if (assessments.length < 5) return null;
  const sequence = tf.tensor3d([
    assessments.slice(-5).map(a => [
      (a.symptoms.temperature - 36) / 4,
      (a.symptoms.heartRate - 60) / 60,
      (a.symptoms.oxygenLevel - 80) / 20,
      a.symptoms.cough ? 1 : 0,
      a.symptoms.breathingDifficulty ? 1 : 0,
      (new Date(a.timestamp).getTime() - new Date('2024-03-20T09:00:00Z').getTime()) / (5 * 12 * 60 * 60 * 1000),
    ]),
  ]);
  const prediction = model.predict(sequence) as tf.Tensor;
  const statusIndex = prediction.argMax(-1).dataSync()[0];
  sequence.dispose();
  prediction.dispose();
  return ['Improving', 'Stable', 'Needs Attention', 'Critical'][statusIndex] as PatientStatus;
}

function prepareChartData(assessments: Reminder[]) {
  const labels = assessments.map(a => new Date(a.timestamp).toLocaleDateString());
  const temperatures = assessments.map(a => a.symptoms.temperature);
  const heartRates = assessments.map(a => a.symptoms.heartRate);
  const oxygenLevels = assessments.map(a => a.symptoms.oxygenLevel);

  return {
    labels,
    datasets: [
      {
        label: 'Temperature (°C)',
        data: temperatures,
        borderColor: 'rgba(255, 99, 132, 1)',
        backgroundColor: 'rgba(255, 99, 132, 0.2)',
        fill: false,
        tension: 0.1,
      },
      {
        label: 'Heart Rate (bpm)',
        data: heartRates,
        borderColor: 'rgba(54, 162, 235, 1)',
        backgroundColor: 'rgba(54, 162, 235, 0.2)',
        fill: false,
        tension: 0.1,
      },
      {
        label: 'Oxygen Level (%)',
        data: oxygenLevels,
        borderColor: 'rgba(75, 192, 192, 1)',
        backgroundColor: 'rgba(75, 192, 192, 0.2)',
        fill: false,
        tension: 0.1,
      },
    ],
  };
}

function exportPatientReport(record: PatientRecord) {
  const doc = new jsPDF();
  const pageWidth = doc.internal.pageSize.getWidth();
  let y = 20;

  doc.setFontSize(18);
  doc.text(`Patient Report: ${record.patientId}`, pageWidth / 2, y, { align: 'center' });
  y += 10;

  doc.setFontSize(14);
  doc.text('Summary', 20, y);
  y += 10;

  doc.setFontSize(12);
  const latestAssessment = record.assessments[record.assessments.length - 1];
  const currentStatus = latestAssessment ? calculatePatientStatus(latestAssessment.symptoms) : 'N/A';
  doc.text(`Current Status: ${currentStatus}`, 20, y);
  y += 10;
  doc.text(`Total Assessments: ${record.assessments.length}`, 20, y);
  y += 10;
  doc.text(`Badges: ${record.badges && record.badges.length > 0 ? record.badges.join(', ') : 'None'}`, 20, y);
  y += 20;

  doc.setFontSize(14);
  doc.text('Assessments', 20, y);
  y += 10;

  doc.setFontSize(12);
  record.assessments.forEach((assessment, index) => {
    if (y > 270) {
      doc.addPage();
      y = 20;
    }
    const status = calculatePatientStatus(assessment.symptoms);
    doc.text(`Assessment ${index + 1}: ${assessment.title}`, 20, y);
    y += 7;
    doc.text(`Timestamp: ${new Date(assessment.timestamp).toLocaleString()}`, 30, y);
    y += 7;
    doc.text(`Temperature: ${assessment.symptoms.temperature.toFixed(1)}°C`, 30, y);
    y += 7;
    doc.text(`Heart Rate: ${assessment.symptoms.heartRate} bpm`, 30, y);
    y += 7;
    doc.text(`Oxygen Level: ${assessment.symptoms.oxygenLevel}%`, 30, y);
    y += 7;
    doc.text(`Cough: ${assessment.symptoms.cough ? 'Present' : 'Absent'}`, 30, y);
    y += 7;
    doc.text(`Breathing Difficulty: ${assessment.symptoms.breathingDifficulty ? 'Yes' : 'No'}`, 30, y);
    y += 7;
    doc.text(`Status: ${status}`, 30, y);
    y += 7;
    if (assessment.symptoms.notes) {
      doc.text(`Notes: ${assessment.symptoms.notes}`, 30, y);
      y += 7;
    }
    if (assessment.feedback) {
      doc.text(`Feedback: ${assessment.feedback}`, 30, y);
      y += 7;
    }
    y += 5;
  });

  doc.setFontSize(10);
  doc.text(`Generated on: ${new Date().toLocaleString()}`, 20, doc.internal.pageSize.getHeight() - 10);
  doc.save(`Patient_Report_${record.patientId}.pdf`);
}

function App() {
  const [patientRecords, setPatientRecords] = useState<PatientRecord[]>([]);
  const [showAddForm, setShowAddForm] = useState(false);
  const [newReminder, setNewReminder] = useState({
    title: '',
    timestamp: '',
    patientId: '',
    symptoms: { temperature: 37.0, cough: false, breathingDifficulty: false, heartRate: 80, oxygenLevel: 98, notes: '' },
  });
  const [model, setModel] = useState<tf.Sequential | null>(null);
  const [reminderSchedules, setReminderSchedules] = useState<Record<string, ReminderSchedule>>({});
  const [feedbackInputs, setFeedbackInputs] = useState<Record<string, string>>({});
  const [notifications, setNotifications] = useState<Notification[]>([]);
  const [showCharts, setShowCharts] = useState<Record<string, boolean>>({});

  useEffect(() => {
    const fetchPatients = async () => {
      try {
        const response = await fetch('http://localhost:5000/patients');
        if (!response.ok) throw new Error('Failed to fetch patients');
        const data = await response.json();
        setPatientRecords(data);

        const schedules: Record<string, ReminderSchedule> = {};
        for (const record of data) {
          try {
            const res = await fetch(`http://localhost:5000/patients/${record.patientId}/reminder-schedule`);
            if (res.ok) {
              schedules[record.patientId] = await res.json();
            } else {
              console.error(`Failed to fetch reminder schedule for ${record.patientId}: ${res.status}`);
              schedules[record.patientId] = { patientId: record.patientId, adherenceRate: 0, frequency: 'N/A', nextReminder: 'Error' };
            }
          } catch (err) {
            console.error(`Error fetching reminder schedule for ${record.patientId}:`, err);
            schedules[record.patientId] = { patientId: record.patientId, adherenceRate: 0, frequency: 'N/A', nextReminder: 'Error' };
          }
        }
        setReminderSchedules(schedules);

        if (data.length > 0) {
          const lstmModel = createLSTMModel();
          const { xs, ys } = prepareTrainingData(data);
          await lstmModel.fit(xs, ys, {
            epochs: 50,
            batchSize: 1,
            verbose: 1,
            callbacks: { onEpochEnd: (epoch, logs) => console.log(`Epoch ${epoch}: loss = ${logs?.loss}`) },
          });
          setModel(lstmModel);
          xs.dispose();
          ys.dispose();
        }
      } catch (err) {
        console.error('Error fetching patients:', err);
      }
    };

    fetchPatients();
  }, []);

  const addNotification = async (patientId: string, message: string) => {
    try {
      await fetch('http://localhost:5000/notifications', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ patientId, message }),
      });
      setNotifications(prev => [...prev, { id: Date.now(), patientId, message }]);
    } catch (err) {
      console.error('Error logging notification:', err);
    }
  };

  const dismissNotification = (id: number) => {
    setNotifications(prev => prev.filter(n => n.id !== id));
  };

  const toggleComplete = async (patientId: string, reminderId: number) => {
    try {
      const patient = patientRecords.find(r => r.patientId === patientId);
      if (!patient) return;

      const assessment = patient.assessments.find(a => a.id === reminderId);
      if (!assessment) return;

      const updatedPatient = await fetch(
        `http://localhost:5000/patients/${patientId}/assessments/${reminderId}`,
        {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ completed: !assessment.completed }),
        }
      ).then(res => res.json());

      setPatientRecords(prev =>
        prev.map(record => (record.patientId === patientId ? updatedPatient : record))
      );

      const latestAssessment = updatedPatient.assessments[updatedPatient.assessments.length - 1];
      const status = calculatePatientStatus(latestAssessment.symptoms);
      if (status === 'Critical') {
        const message = `Patient ${patientId} is in Critical condition! Immediate attention required.`;
        await addNotification(patientId, message);
      }

      const allCompleted = updatedPatient.assessments.every((a: Reminder) => a.completed);
      if (allCompleted) {
        await fetch(`http://localhost:5000/patients/${patientId}/badges`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ badge: 'Consistent' }),
        });
        setPatientRecords(prev =>
          prev.map(record =>
            record.patientId === patientId
              ? { ...record, badges: [...(record.badges || []), 'Consistent'] }
              : record
          )
        );
      }

      const res = await fetch(`http://localhost:5000/patients/${patientId}/reminder-schedule`);
      const scheduleData = await res.json();
      setReminderSchedules(prev => ({ ...prev, [patientId]: scheduleData }));
    } catch (err) {
      console.error('Error toggling completion:', err);
    }
  };

  const submitFeedback = async (patientId: string, reminderId: number) => {
    try {
      const feedback = feedbackInputs[`${patientId}-${reminderId}`] || '';
      if (!feedback) return;

      const updatedPatient = await fetch(
        `http://localhost:5000/patients/${patientId}/assessments/${reminderId}/feedback`,
        {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ feedback }),
        }
      ).then(res => res.json());

      setPatientRecords(prev =>
        prev.map(record => (record.patientId === patientId ? updatedPatient : record))
      );
      setFeedbackInputs(prev => ({ ...prev, [`${patientId}-${reminderId}`]: '' }));
    } catch (err) {
      console.error('Error submitting feedback:', err);
    }
  };

  const addReminder = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newReminder.title || !newReminder.timestamp || !newReminder.patientId) return;

    const newAssessment: Reminder = {
      id: Date.now(),
      title: newReminder.title,
      timestamp: newReminder.timestamp,
      completed: false,
      patientId: newReminder.patientId,
      symptoms: { ...newReminder.symptoms },
      feedback: '',
    };

    try {
      const existingPatient = patientRecords.find(r => r.patientId === newReminder.patientId);
      if (existingPatient) {
        const updatedPatient = await fetch(
          `http://localhost:5000/patients/${newReminder.patientId}/assessments`,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(newAssessment),
          }
        ).then(res => res.json());

        setPatientRecords(prev =>
          prev.map(record => (record.patientId === newReminder.patientId ? updatedPatient : record))
        );

        const latestAssessment = updatedPatient.assessments[updatedPatient.assessments.length - 1];
        const status = calculatePatientStatus(latestAssessment.symptoms);
        if (status === 'Critical') {
          const message = `Patient ${newReminder.patientId} is in Critical condition! Immediate attention required.`;
          await addNotification(newReminder.patientId, message);
        }
      } else {
        const newPatient = { patientId: newReminder.patientId, assessments: [newAssessment] };
        await fetch('http://localhost:5000/patients', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(newPatient),
        }).then(res => res.json());
        setPatientRecords(prev => [...prev, newPatient]);

        const status = calculatePatientStatus(newAssessment.symptoms);
        if (status === 'Critical') {
          const message = `Patient ${newReminder.patientId} is in Critical condition! Immediate attention required.`;
          await addNotification(newReminder.patientId, message);
        }
      }

      const res = await fetch(`http://localhost:5000/patients/${newReminder.patientId}/reminder-schedule`);
      const scheduleData = await res.json();
      setReminderSchedules(prev => ({ ...prev, [newReminder.patientId]: scheduleData }));

      setNewReminder({
        title: '',
        timestamp: '',
        patientId: '',
        symptoms: { temperature: 37.0, cough: false, breathingDifficulty: false, heartRate: 80, oxygenLevel: 98, notes: '' },
      });
      setShowAddForm(false);
    } catch (err) {
      console.error('Error adding assessment:', err);
    }
  };

  const toggleChart = (patientId: string) => {
    setShowCharts(prev => ({ ...prev, [patientId]: !prev[patientId] }));
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-purple-500 via-pink-500 to-orange-500">
      <div className="container mx-auto px-4 py-8">
        <div className="bg-white/90 backdrop-blur-sm rounded-2xl shadow-xl p-6 max-w-3xl mx-auto">
          {notifications.length > 0 && (
            <div className="mb-6 space-y-2">
              {notifications.map(notification => (
                <div key={notification.id} className="bg-red-100 border-l-4 border-red-500 text-red-700 p-4 rounded-lg flex justify-between items-center">
                  <div className="flex items-center gap-2">
                    <AlertTriangle size={20} />
                    <span>{notification.message}</span>
                  </div>
                  <button onClick={() => dismissNotification(notification.id)} className="text-red-700 hover:text-red-900">
                    <X size={20} />
                  </button>
                </div>
              ))}
            </div>
          )}

          <header className="text-center mb-8">
            <h1 className="text-4xl font-bold text-gray-800 mb-2">Patient Monitoring Dashboard</h1>
            <p className="text-gray-600">Comprehensive COVID-19 Patient Care Tracking</p>
          </header>

          <div className="mb-6 flex justify-between items-center">
            <h2 className="text-2xl font-semibold text-gray-800 flex items-center gap-2">
              <Stethoscope className="text-purple-500" />
              Patient Assessments
            </h2>
            <button onClick={() => setShowAddForm(true)} className="bg-purple-500 hover:bg-purple-600 text-white px-4 py-2 rounded-lg flex items-center gap-2 transition-colors">
              <Plus size={20} /> New Assessment
            </button>
          </div>

          {showAddForm && (
            <form onSubmit={addReminder} className="mb-6 bg-purple-50 p-6 rounded-lg">
              <div className="grid grid-cols-1 gap-4">
                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <label className="block text-sm font-medium text-gray-700 mb-1">Patient ID</label>
                    <input type="text" placeholder="e.g., P001" value={newReminder.patientId} onChange={e => setNewReminder({ ...newReminder, patientId: e.target.value })} className="p-2 border rounded-lg w-full" />
                  </div>
                  <div>
                    <label className="block text-sm font-medium text-gray-700 mb-1">Assessment Title</label>
                    <input type="text" placeholder="e.g., Morning Checkup" value={newReminder.title} onChange={e => setNewReminder({ ...newReminder, title: e.target.value })} className="p-2 border rounded-lg w-full" />
                  </div>
                </div>
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-1">Timestamp</label>
                  <input type="datetime-local" value={newReminder.timestamp} onChange={e => setNewReminder({ ...newReminder, timestamp: e.target.value })} className="p-2 border rounded-lg w-full" />
                </div>
                <div className="grid grid-cols-3 gap-4">
                  <div>
                    <label className="block text-sm font-medium text-gray-700 mb-1">Temperature (°C)</label>
                    <input type="number" step="0.1" value={newReminder.symptoms.temperature} onChange={e => setNewReminder({ ...newReminder, symptoms: { ...newReminder.symptoms, temperature: parseFloat(e.target.value) } })} className="p-2 border rounded-lg w-full" />
                  </div>
                  <div>
                    <label className="block text-sm font-medium text-gray-700 mb-1">Heart Rate (bpm)</label>
                    <input type="number" value={newReminder.symptoms.heartRate} onChange={e => setNewReminder({ ...newReminder, symptoms: { ...newReminder.symptoms, heartRate: parseInt(e.target.value) } })} className="p-2 border rounded-lg w-full" />
                  </div>
                  <div>
                    <label className="block text-sm font-medium text-gray-700 mb-1">Oxygen Level (%)</label>
                    <input type="number" value={newReminder.symptoms.oxygenLevel} onChange={e => setNewReminder({ ...newReminder, symptoms: { ...newReminder.symptoms, oxygenLevel: parseInt(e.target.value) } })} className="p-2 border rounded-lg w-full" />
                  </div>
                </div>
                <div className="flex gap-4">
                  <label className="flex items-center gap-2">
                    <input type="checkbox" checked={newReminder.symptoms.cough} onChange={e => setNewReminder({ ...newReminder, symptoms: { ...newReminder.symptoms, cough: e.target.checked } })} className="rounded text-purple-500" />
                    Cough Present
                  </label>
                  <label className="flex items-center gap-2">
                    <input type="checkbox" checked={newReminder.symptoms.breathingDifficulty} onChange={e => setNewReminder({ ...newReminder, symptoms: { ...newReminder.symptoms, breathingDifficulty: e.target.checked } })} className="rounded text-purple-500" />
                    Breathing Difficulty
                  </label>
                </div>
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-1">Clinical Notes</label>
                  <textarea value={newReminder.symptoms.notes} onChange={e => setNewReminder({ ...newReminder, symptoms: { ...newReminder.symptoms, notes: e.target.value } })} className="p-2 border rounded-lg w-full h-24" placeholder="Enter any additional observations or notes..." />
                </div>
                <div className="flex gap-2">
                  <button type="submit" className="bg-green-500 hover:bg-green-600 text-white px-4 py-2 rounded-lg flex-1">Save Assessment</button>
                  <button type="button" onClick={() => setShowAddForm(false)} className="bg-gray-500 hover:bg-gray-600 text-white px-4 py-2 rounded-lg flex-1">Cancel</button>
                </div>
              </div>
            </form>
          )}

          <div className="space-y-6">
            {patientRecords.map(record => {
              const latestAssessment = record.assessments[record.assessments.length - 1];
              const currentStatus = latestAssessment ? calculatePatientStatus(latestAssessment.symptoms) : 'N/A';
              const predictedStatus = model ? predictStatus(model, record.assessments) : null;
              const nextTimestamp = latestAssessment ? new Date(new Date(latestAssessment.timestamp).getTime() + 24 * 60 * 60 * 1000).toLocaleString() : 'N/A';
              const chartData = prepareChartData(record.assessments);

              return (
                <div key={record.patientId} className="bg-purple-50 p-4 rounded-lg">
                  <div className="flex justify-between items-center mb-4">
                    <h3 className="text-xl font-semibold text-gray-800">Patient {record.patientId}</h3>
                    <button onClick={() => exportPatientReport(record)} className="bg-green-500 hover:bg-green-600 text-white px-4 py-2 rounded-lg flex items-center gap-2">
                      <Download size={20} /> Export Report
                    </button>
                  </div>

                  <div className="mb-6 p-4 bg-gradient-to-r from-purple-200 to-blue-200 rounded-lg shadow-md">
                    <div className="flex items-center gap-2 mb-2">
                      <TrendingUp className="text-purple-600" size={24} />
                      <h4 className="text-lg font-semibold text-gray-800">Predicted Status (Next 24 Hours)</h4>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="text-gray-600">Current Status:</span>
                      <span className={`font-medium ${getStatusColor(currentStatus)}`}>{currentStatus}</span>
                    </div>
                    <div className="flex items-center gap-2 mt-1">
                      <span className="text-gray-600">Predicted by {nextTimestamp}:</span>
                      {predictedStatus ? (
                        <span className={`font-bold text-lg ${getStatusColor(predictedStatus)}`}>{predictedStatus}</span>
                      ) : (
                        <span className="text-gray-500 italic">Insufficient data (need 5+ assessments)</span>
                      )}
                    </div>
                    <div className="mt-2 text-gray-600">
                      <span className="font-medium">Next Reminder:</span>{' '}
                      {reminderSchedules[record.patientId]?.nextReminder === 'Error' ? (
                        <span className="text-red-500">Failed to load</span>
                      ) : reminderSchedules[record.patientId]?.nextReminder ? (
                        <>
                          {new Date(reminderSchedules[record.patientId].nextReminder).toLocaleString()} ({reminderSchedules[record.patientId]?.frequency})
                        </>
                      ) : (
                        'N/A (Calculating...)'
                      )}
                    </div>
                    <div className="mt-2 text-gray-600">
                      <span className="font-medium">Badges:</span>{' '}
                      {record.badges && record.badges.length > 0 ? record.badges.join(', ') : 'None'}
                    </div>
                  </div>

                  <div className="mb-6">
                    <button onClick={() => toggleChart(record.patientId)} className="bg-blue-500 hover:bg-blue-600 text-white px-4 py-2 rounded-lg flex items-center gap-2">
                      <BarChart2 size={20} /> {showCharts[record.patientId] ? 'Hide Health Trends' : 'Show Health Trends'}
                    </button>
                    {showCharts[record.patientId] && record.assessments.length > 0 && (
                      <div className="mt-4 p-4 bg-white rounded-lg shadow-md">
                        <h4 className="text-lg font-semibold text-gray-800 mb-4">Health Trends Over Time</h4>
                        <Line data={chartData} options={{ responsive: true, plugins: { legend: { position: 'top' }, title: { display: true, text: `Health Metrics for Patient ${record.patientId}` } }, scales: { x: { title: { display: true, text: 'Date' } }, y: { title: { display: true, text: 'Value' }, beginAtZero: false } } }} />
                      </div>
                    )}
                  </div>

                  <div className="space-y-4">
                    {record.assessments.map(reminder => {
                      const status = calculatePatientStatus(reminder.symptoms);
                      const feedbackKey = `${record.patientId}-${reminder.id}`;
                      return (
                        <div key={reminder.id} className={`p-4 rounded-lg transition-all transform hover:scale-[1.02] ${reminder.completed ? 'bg-green-50 border-2 border-green-200' : 'bg-white border-2 border-purple-200'}`}>
                          <div className="flex flex-col gap-3">
                            <div className="flex items-center justify-between">
                              <div className="flex items-center gap-3">
                                <button onClick={() => toggleComplete(record.patientId, reminder.id)} className={`w-6 h-6 rounded-full flex items-center justify-center ${reminder.completed ? 'bg-green-500 text-white' : 'border-2 border-purple-500'}`}>
                                  {reminder.completed && <Check size={16} />}
                                </button>
                                <span className={`${reminder.completed ? 'line-through text-gray-500' : 'text-gray-800'}`}>{reminder.title}</span>
                              </div>
                              <div className="flex items-center gap-1 text-gray-600">
                                <Clock size={16} className="text-purple-500" />
                                <span>{new Date(reminder.timestamp).toLocaleString()}</span>
                              </div>
                            </div>
                            <div className="grid grid-cols-2 gap-4 mt-2">
                              <div className="space-y-2">
                                <div className="flex items-center gap-2">
                                  <Thermometer className="text-red-500" size={16} />
                                  <span className={`${reminder.symptoms.temperature > 37.5 ? 'text-red-500 font-medium' : 'text-gray-600'}`}>Temperature: {reminder.symptoms.temperature.toFixed(1)}°C</span>
                                </div>
                                <div className="flex items-center gap-2">
                                  <Heart className="text-red-500" size={16} />
                                  <span className={`${reminder.symptoms.heartRate > 100 ? 'text-red-500 font-medium' : 'text-gray-600'}`}>Heart Rate: {reminder.symptoms.heartRate} bpm</span>
                                </div>
                                <div className="flex items-center gap-2">
                                  <Activity className="text-blue-500" size={16} />
                                  <span className={`${reminder.symptoms.oxygenLevel < 95 ? 'text-red-500 font-medium' : 'text-gray-600'}`}>Oxygen Level: {reminder.symptoms.oxygenLevel}%</span>
                                </div>
                              </div>
                              <div className="space-y-2">
                                <div className="flex items-center gap-2">
                                  <span className="text-gray-600">Cough: {reminder.symptoms.cough ? 'Present' : 'Absent'}</span>
                                </div>
                                <div className="flex items-center gap-2">
                                  <span className="text-gray-600">Breathing Difficulty: {reminder.symptoms.breathingDifficulty ? 'Yes' : 'No'}</span>
                                </div>
                                <div className="flex items-center gap-2">
                                  {getStatusIcon(status)}
                                  <span className={`font-medium ${getStatusColor(status)}`}>Status: {status}</span>
                                </div>
                              </div>
                            </div>
                            {reminder.symptoms.notes && (
                              <div className="mt-2 text-gray-600 bg-gray-50 p-3 rounded-lg">
                                <p className="font-medium text-sm text-gray-700">Clinical Notes:</p>
                                <p className="text-sm mt-1">{reminder.symptoms.notes}</p>
                              </div>
                            )}
                            {reminder.feedback && (
                              <div className="mt-2 text-gray-600 bg-blue-50 p-3 rounded-lg">
                                <p className="font-medium text-sm text-gray-700">Patient Feedback:</p>
                                <p className="text-sm mt-1">{reminder.feedback}</p>
                              </div>
                            )}
                            <div className="mt-2">
                              <label className="block text-sm font-medium text-gray-700 mb-1">Add Feedback</label>
                              <div className="flex gap-2">
                                <input type="text" value={feedbackInputs[feedbackKey] || ''} onChange={e => setFeedbackInputs(prev => ({ ...prev, [feedbackKey]: e.target.value }))} placeholder="Enter feedback (e.g., Felt better after this checkup)" className="p-2 border rounded-lg w-full" />
                                <button onClick={() => submitFeedback(record.patientId, reminder.id)} className="bg-blue-500 hover:bg-blue-600 text-white px-4 py-2 rounded-lg">Submit</button>
                              </div>
                            </div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>

          <div className="mt-8 p-4 bg-purple-50 rounded-lg">
            <div className="flex items-center gap-2 text-purple-700">
              <User className="text-purple-500" />
              <span className="font-medium">24/7 Clinical Support Available</span>
            </div>
            <p className="text-gray-600 mt-2">For urgent medical concerns or questions about patient care, contact the clinical support team immediately.</p>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;
