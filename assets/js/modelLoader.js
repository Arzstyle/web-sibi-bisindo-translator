import { setLoadedModels, setModelLoadError } from './config.js';
import { initSymPrototypesAndRestAnchors } from './bisindoEngine.js';
import { showNotice } from './uiSpeech.js';

const MODEL_PATHS = {
    sibiModel: './assets/models/sibi_model.json',
    bisindoMotionModel: './assets/models/bisindo_motion_model.json',
    guidePoses: './assets/data/guide_poses.json',
    bisindoWordGuides: './assets/data/bisindo_word_guides.json'
};

export function unpackInt8MLP(packed) {
    const shapes = [[378, 256], [256, 128], [128, 40]];
    const weights = [];
    for (let l = 0; l < 3; l++) {
        const bin = atob(packed.w_b64[l]);
        const rows = shapes[l][0];
        const cols = shapes[l][1];
        const colScales = packed.w_scales[l];
        const out = new Float32Array(rows * cols);
        for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
                const idx = r * cols + c;
                let byteVal = bin.charCodeAt(idx);
                if (byteVal >= 128) byteVal -= 256;
                out[idx] = (byteVal / 127.0) * colScales[c];
            }
        }
        weights.push(out);
    }
    return {
        mean: new Float32Array(packed.mean),
        scale: new Float32Array(packed.scale),
        w0: weights[0],
        w1: weights[1],
        w2: weights[2],
        b0: new Float32Array(packed.b[0]),
        b1: new Float32Array(packed.b[1]),
        b2: new Float32Array(packed.b[2])
    };
}

async function fetchJsonAsset(url) {
    const res = await fetch(url);
    if (!res.ok) {
        throw new Error(`Gagal memuat ${url} (HTTP ${res.status})`);
    }
    return res.json();
}

export async function loadAllModels() {
    const camStatusEl = document.getElementById('camStatusText');
    const holdStatusEl = document.getElementById('holdStatusLabel');

    if (window.location.protocol === 'file:') {
        const msg =
            'Aplikasi ini menggunakan ES Modules & fetch() JSON sehingga tidak bisa dibuka langsung via file://. ' +
            'Jalankan melalui local server (misal: python -m http.server 8000 lalu buka http://localhost:8000).';
        setModelLoadError(new Error(msg));
        if (camStatusEl) camStatusEl.textContent = 'Jalankan via local server (http://localhost:8000)';
        if (holdStatusEl) holdStatusEl.textContent = msg;
        showNotice(msg);
        return false;
    }

    try {
        if (camStatusEl) camStatusEl.textContent = 'Memuat bobot model SIBI & BISINDO...';
        const [sibiModel, dualBisindoRaw, guidePoses, bisindoWordGuides] = await Promise.all([
            fetchJsonAsset(MODEL_PATHS.sibiModel),
            fetchJsonAsset(MODEL_PATHS.bisindoMotionModel),
            fetchJsonAsset(MODEL_PATHS.guidePoses),
            fetchJsonAsset(MODEL_PATHS.bisindoWordGuides)
        ]);

        const motionMlp = unpackInt8MLP(dualBisindoRaw.motion_mlp);
        const poseSeqMlp = unpackInt8MLP(dualBisindoRaw.pose_mlp);

        setLoadedModels({
            sibiModel,
            guidePoses,
            dualBisindoRaw,
            bisindoWordGuides,
            motionMlp,
            poseSeqMlp
        });

        initSymPrototypesAndRestAnchors();

        if (camStatusEl && !camStatusEl.textContent.includes('Aktif')) {
            camStatusEl.textContent = 'Kamera belum aktif';
        }
        return true;
    } catch (err) {
        setModelLoadError(err);
        const friendlyMsg =
            'Gagal memuat file model JSON. Pastikan aplikasi dijalankan lewat local server (misal: python -m http.server 8000) dan seluruh file di folder assets/ tersedia.';
        if (camStatusEl) camStatusEl.textContent = 'Gagal memuat model JSON';
        if (holdStatusEl) holdStatusEl.textContent = friendlyMsg;
        showNotice(friendlyMsg);
        console.error('[modelLoader] Error loading models:', err);
        return false;
    }
}
