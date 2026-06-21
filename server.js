const express = require('express');
const multer = require('multer');
const axios = require('axios');
const cors = require('cors');
const FormData = require('form-data');
const fs = require('fs');

const app = express();
const PORT = 3000;

app.use(cors());
app.use(express.json());

const upload = multer({ dest: 'uploads/' });

app.post('/api/train', upload.single('file'), async (req, res) => {
    try {
        if (!req.file) return res.status(400).json({ error: 'No file uploaded.' });
        const targetColumn = req.body.target_column;
        if (!targetColumn) return res.status(400).json({ error: "Missing target_column." });

        const pythonForm = new FormData();
        pythonForm.append('file', fs.createReadStream(req.file.path), req.file.originalname);
        pythonForm.append('target_column', targetColumn);

        console.log(`Forwarding ${req.file.originalname} to Python ML Engine...`);

        const pythonResponse = await axios.post('http://127.0.0.1:5000/train', pythonForm, {
            headers: { ...pythonForm.getHeaders() }
        });

        fs.unlinkSync(req.file.path);
        return res.status(200).json(pythonResponse.data);
    } catch (error) {
        if (req.file && fs.existsSync(req.file.path)) fs.unlinkSync(req.file.path);
        console.error('Error bridging to ML Engine:', error.message);
        return res.status(500).json({ error: 'Failed to communicate with ML engine.' });
    }
});

app.listen(PORT, () => {
    console.log(`🚀 ModelForge Backend Core live on http://localhost:${PORT}`);
});
