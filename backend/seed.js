const mongoose = require('mongoose');

// Define Patient Schema (same as in server.js, simplified for seeding)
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

const Patient = mongoose.model('Patient', patientSchema);

// Simulated Patient Data
const generatePatientData = (patientId, numAssessments, trend) => {
    const baseDate = new Date(); // Use current date for relevance
    baseDate.setDate(baseDate.getDate() - 5); // Start 5 days ago

    const assessments = [];
    for (let i = 0; i < numAssessments; i++) {
        const timestamp = new Date(baseDate.getTime() + i * 12 * 60 * 60 * 1000).toISOString(); // 12-hour intervals
        let temperature = 37.0, heartRate = 80, oxygenLevel = 98, cough = false, breathingDifficulty = false, notes = '';

        if (trend === 'stable') {
            temperature = 37.0 + Math.random() * 0.5; // Slight variation
            heartRate = 80 + Math.floor(Math.random() * 10);
            oxygenLevel = 97 + Math.floor(Math.random() * 2);
            cough = Math.random() > 0.8;
            breathingDifficulty = Math.random() > 0.95;
            notes = 'Patient remains stable with minor fluctuations.';
        } else if (trend === 'deteriorating') {
            temperature = 37.0 + i * 0.2; // Increasing fever
            heartRate = 80 + i * 3; // Rising heart rate
            oxygenLevel = 98 - i * 1; // Dropping oxygen
            cough = i > 2;
            breathingDifficulty = i > 4;
            notes = `Patient showing ${i > 3 ? 'significant' : 'mild'} deterioration.`;
        } else if (trend === 'improving') {
            temperature = 38.5 - i * 0.2; // Decreasing fever
            heartRate = 100 - i * 2; // Normalizing heart rate
            oxygenLevel = 92 + i * 0.5; // Improving oxygen
            cough = i < 3;
            breathingDifficulty = i < 2;
            notes = 'Patient improving steadily.';
        }

        assessments.push({
            id: Date.now() + i,
            title: `Checkup ${i + 1}`,
            timestamp,
            completed: true,
            symptoms: { temperature, cough, breathingDifficulty, heartRate, oxygenLevel, notes },
        });
    }
    return assessments;
};

// Seed Data
const seedData = [
    { patientId: 'P001', assessments: generatePatientData('P001', 8, 'stable') },
    { patientId: 'P002', assessments: generatePatientData('P002', 8, 'deteriorating') },
    { patientId: 'P003', assessments: generatePatientData('P003', 8, 'improving') },
    { patientId: 'P004', assessments: generatePatientData('P004', 6, 'stable') },
    { patientId: 'P005', assessments: generatePatientData('P005', 7, 'deteriorating') },
];

// Connect to MongoDB and Seed
// Using environment variable or default URI
const mongoURI = process.env.MONGO_URI || 'mongodb://localhost:27017/patient-monitoring';

mongoose.connect(mongoURI)
.then(async () => {
    console.log('Connected to MongoDB');
    // Clear existing data
    await Patient.deleteMany({});
    
    // Insert new data
    await Patient.insertMany(seedData);
    
    console.log('Data seeded successfully');
    mongoose.connection.close();
})
.catch(err => {
    console.error('Error seeding data:', err);
    mongoose.connection.close();
});
