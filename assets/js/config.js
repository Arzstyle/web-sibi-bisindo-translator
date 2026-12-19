// Hand landmark skeleton connections and palm indices

export const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]
];
export const PALM_INDICES = [0, 1, 2, 5, 9, 13, 17];

// Normalized top-bar camera shortcut zones (top 14.5% of frame)
export const SPACE_CORNER_ZONE = { xMax: 0.21, yMax: 0.145 };
export const MODE_SWITCH_ZONE = { xMin: 0.37, xMax: 0.63, yMax: 0.145 };
export const VOICE_CORNER_ZONE = { xMin: 0.79, yMax: 0.145 };

// Runtime model & guide bindings populated by modelLoader.js
export let SIBI_MODEL = null;
export let GUIDE_POSES = {};
export let DUAL_BISINDO_RAW = null;
export let BISINDO_WORD_GUIDES = {};
export let ALL_LETTERS = [];
export let ALL_WORDS = [];
export let TWO_HAND_WORDS_SET = new Set();
export let MOTION_MLP = null;
export let POSE_SEQ_MLP = null;
export let modelsReady = false;
export let modelLoadError = null;

export function setLoadedModels({
    sibiModel,
    guidePoses,
    dualBisindoRaw,
    bisindoWordGuides,
    motionMlp,
    poseSeqMlp
}) {
    SIBI_MODEL = sibiModel;
    GUIDE_POSES = guidePoses;
    DUAL_BISINDO_RAW = dualBisindoRaw;
    BISINDO_WORD_GUIDES = bisindoWordGuides;
    ALL_LETTERS = Object.keys(GUIDE_POSES);
    ALL_WORDS = DUAL_BISINDO_RAW.classes;
    TWO_HAND_WORDS_SET = new Set(DUAL_BISINDO_RAW.two_hand_words);
    MOTION_MLP = motionMlp;
    POSE_SEQ_MLP = poseSeqMlp;
    modelsReady = true;
    modelLoadError = null;
}

export function setModelLoadError(err) {
    modelsReady = false;
    modelLoadError = err;
}

// Shared application state
export const state = {
    cameraRunning: false,
    mirror: true,
    appMode: 'hybrid',
    activeWordScope: 'PKG_1',
    autoSpeakWord: false,
    completedWords: [],
    completedWordTypes: [],
    currentWord: '',
    holdTargetSec: 1.0,
    confidenceThreshold: 0.58,
    // Two-phase BISINDO motion tracking (record while moving, lock after settle)
    motionSettleTargetSec: 0.45,
    motionStartThreshold: 0.026,
    motionSettleThreshold: 0.017,
    handEntryStartMs: 0,
    isRecordingMotion: false,
    motionStartMs: 0,
    lastActiveMotionMs: 0,
    motionFrames: [],
    settledEndFrames: [],
    totalPathDisplacement: 0,
    wristTrailLeft: [],
    wristTrailRight: [],
    lastValidHands: [],
    lastValidHandsMs: 0,
    prevHandsForVelocity: null,
    smoothedVelocity: 0,
    lastWordLockMs: 0,
    recentWordPredictions: [],
    // SIBI alphabet tracking state
    candidateLetter: null,
    candidateStartMs: 0,
    candidateMismatchStartMs: 0,
    recentLetterVotes: [],
    smoothedHands: [null, null],
    lastSmoothMs: 0,
    lastLockMs: 0,
    lastHandDetectedMs: 0,
    activeGuideLetter: 'A',
    activeGuideWord: 'Apa',
    selectedWordCategory: 'PKG_1',
    pinkyTrail: [],
    indexTrail: [],
    poseIAnchorStartMs: 0,
    poseDAnchorStartMs: 0,
    jArmed: false,
    zArmed: false,
    lastPinkySeenMs: 0,
    lastIndexSeenMs: 0,
    dynamicLockCooldownMs: 0,
    // Top-bar touch shortcut timers
    spaceCornerTouchStartMs: 0,
    modeCornerTouchStartMs: 0,
    voiceCornerTouchStartMs: 0,
    shortcutCooldownMs: 0,
    lastShortcutLabel: '',
    lastShortcutFlashMs: 0
};

export function resetMotionRecordingState() {
    state.isRecordingMotion = false;
    state.motionFrames = [];
    state.settledEndFrames = [];
    state.totalPathDisplacement = 0;
    state.recentWordPredictions = [];
}
