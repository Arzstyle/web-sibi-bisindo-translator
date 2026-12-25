import { SIBI_MODEL, state } from './config.js';

// SIBI alphabet inference (63-feature normalization, RBF-SVM + MLP ensemble, dynamic J/Z)
export function normalizeOneHand63(lms, flipX = false) {
    const wx = lms[0].x;
    const wy = lms[0].y;
    const wz = lms[0].z || 0;
    const signX = flipX ? -1.0 : 1.0;

    const rel = [];
    let maxDist = 0;
    for (let i = 0; i < 21; i++) {
        const dx = (lms[i].x - wx) * signX;
        const dy = lms[i].y - wy;
        const dz = (lms[i].z || 0) - wz;
        const d = Math.hypot(dx, dy, dz);
        if (d > maxDist) maxDist = d;
        rel.push(dx, dy, dz);
    }

    const scale = maxDist > 1e-6 ? maxDist : 1.0;
    const feats = new Float32Array(63);
    for (let i = 0; i < 63; i++) {
        feats[i] = rel[i] / scale;
    }
    return feats;
}

function svmProba(x, m) {
    const k = m.n_support.length;
    const kv = m.sv.map(s => {
        let q = 0;
        for (let f = 0; f < 63; f++) {
            const d = x[f] - s[f];
            q += d * d;
        }
        return Math.exp(-m.gamma * q);
    });
    const start = [0];
    for (let i = 0; i < k; i++) start.push(start[i] + m.n_support[i]);
    const r = Array.from({ length: k }, () => new Float64Array(k));
    let p = 0;
    for (let i = 0; i < k; i++) {
        for (let j = i + 1; j < k; j++, p++) {
            let dec = m.intercept[p];
            for (let s = start[i]; s < start[i + 1]; s++) dec += m.dual_coef[j - 1][s] * kv[s];
            for (let s = start[j]; s < start[j + 1]; s++) dec += m.dual_coef[i][s] * kv[s];
            const f = dec * m.probA[p] + m.probB[p];
            let pr = f >= 0 ? Math.exp(-f) / (1 + Math.exp(-f)) : 1 / (1 + Math.exp(f));
            pr = Math.min(Math.max(pr, 1e-7), 1 - 1e-7);
            r[i][j] = pr;
            r[j][i] = 1 - pr;
        }
    }
    const Q = Array.from({ length: k }, () => new Float64Array(k));
    const P = new Float64Array(k).fill(1 / k);
    const Qp = new Float64Array(k);
    for (let t = 0; t < k; t++) {
        for (let j = 0; j < k; j++) {
            if (j !== t) {
                Q[t][t] += r[j][t] * r[j][t];
                Q[t][j] = -r[j][t] * r[t][j];
            }
        }
    }
    for (let it = 0; it < Math.max(100, k); it++) {
        let pQp = 0;
        for (let t = 0; t < k; t++) {
            Qp[t] = 0;
            for (let j = 0; j < k; j++) Qp[t] += Q[t][j] * P[j];
            pQp += P[t] * Qp[t];
        }
        let err = 0;
        for (let t = 0; t < k; t++) err = Math.max(err, Math.abs(Qp[t] - pQp));
        if (err < 0.005 / k) break;
        for (let t = 0; t < k; t++) {
            const d = (-Qp[t] + pQp) / Q[t][t];
            P[t] += d;
            pQp = (pQp + d * (d * Q[t][t] + 2 * Qp[t])) / (1 + d) / (1 + d);
            for (let j = 0; j < k; j++) {
                Qp[j] = (Qp[j] + d * Q[t][j]) / (1 + d);
                P[j] /= (1 + d);
            }
        }
    }
    return P;
}

export function evaluateSingleOrientation(feats63) {
    const classes = SIBI_MODEL.classes;
    const nClasses = classes.length;

    const rbfScores = svmProba(feats63, SIBI_MODEL.svm);

    let vec = feats63;
    const weights = SIBI_MODEL.mlp.weights;
    const biases = SIBI_MODEL.mlp.biases;

    for (let l = 0; l < weights.length; l++) {
        const W = weights[l];
        const b = biases[l];
        const outLen = b.length;
        const inLen = vec.length;
        const next = new Float32Array(outLen);
        const isLast = (l === weights.length - 1);

        for (let j = 0; j < outLen; j++) {
            let sum = b[j];
            for (let i = 0; i < inLen; i++) {
                sum += vec[i] * W[i][j];
            }
            next[j] = isLast ? sum : (sum > 0 ? sum : 0);
        }

        if (isLast) {
            let maxVal = -Infinity;
            for (let j = 0; j < outLen; j++) {
                if (next[j] > maxVal) maxVal = next[j];
            }
            let sumExp = 0;
            for (let j = 0; j < outLen; j++) {
                next[j] = Math.exp(next[j] - maxVal);
                sumExp += next[j];
            }
            for (let j = 0; j < outLen; j++) {
                next[j] /= sumExp;
            }
        }
        vec = next;
    }

    const combinedScores = new Float32Array(nClasses);
    for (let c = 0; c < nClasses; c++) {
        combinedScores[c] = 0.70 * rbfScores[c] + 0.30 * vec[c];
    }

    const x5 = feats63[5 * 3];
    const x8 = feats63[8 * 3], y8 = feats63[8 * 3 + 1];
    const y9 = feats63[9 * 3 + 1];
    const x12 = feats63[12 * 3], y12 = feats63[12 * 3 + 1];
    const x17 = feats63[17 * 3];
    const d8_12 = Math.hypot(x8 - x12, y8 - y12);

    const rIdx = 16;
    if (d8_12 >= 0.23 || y12 > -0.65 || y8 > -0.65 || (x5 - x17) < -0.05) {
        combinedScores[rIdx] = -1.0;
    }

    const xIdx = 22;
    const x6 = feats63[6 * 3], y6 = feats63[6 * 3 + 1];
    const x7 = feats63[7 * 3], y7 = feats63[7 * 3 + 1];
    const y5 = feats63[5 * 3 + 1];
    const y10 = feats63[10 * 3 + 1];
    const l56 = Math.hypot(x6 - x5, y6 - y5);
    const l67 = Math.hypot(x7 - x6, y7 - y6);
    const l78 = Math.hypot(x8 - x7, y8 - y7);
    const l58 = Math.hypot(x8 - x5, y8 - y5);
    const idxStraight = l58 / (l56 + l67 + l78 + 1e-6);
    const horizSpanIdx = Math.abs(x8 - x5);
    const vertSpanIdx = Math.abs(y8 - y5);

    if (
        idxStraight >= 0.942 ||
        (y6 - y8) <= -0.10 ||
        (y10 - y7) <= 0.10 ||
        y8 >= -0.72 ||
        (horizSpanIdx > 0.30 && horizSpanIdx > vertSpanIdx * 0.90)
    ) {
        combinedScores[xIdx] = -1.0;
    }

    const orientationScale = (y9 < -0.20 && (x5 - x17) < -0.10) ? 0.85 : 1.0;

    let bestIdx = 0;
    let bestScore = -Infinity;
    for (let c = 0; c < nClasses; c++) {
        const sc = combinedScores[c] * orientationScale;
        if (sc > bestScore) {
            bestScore = sc;
            bestIdx = c;
        }
    }

    return {
        letter: classes[bestIdx],
        rawScore: bestScore,
        confidence: Math.min(0.99, Math.max(0.10, bestScore)),
        feats63: feats63
    };
}

export function refineWithAnatomyRules(feats63, mlLetter, mlConf) {
    const pt = (idx) => ({
        x: feats63[idx * 3],
        y: feats63[idx * 3 + 1],
        z: feats63[idx * 3 + 2]
    });

    const p4 = pt(4), p5 = pt(5), p6 = pt(6), p7 = pt(7), p8 = pt(8);
    const p9 = pt(9), p10 = pt(10), p12 = pt(12), p14 = pt(14), p16 = pt(16), p18 = pt(18), p20 = pt(20);

    const d8_12 = Math.hypot(p8.x - p12.x, p8.y - p12.y);
    const d4_6 = Math.hypot(p4.x - p6.x, p4.y - p6.y);
    const d4_10 = Math.hypot(p4.x - p10.x, p4.y - p10.y);
    const d4_12 = Math.hypot(p4.x - p12.x, p4.y - p12.y);

    const knuckleDx = p5.x - p9.x;
    const tipDx = p8.x - p12.x;
    const tipRatio = tipDx / (Math.abs(knuckleDx) > 1e-4 ? knuckleDx : 1e-4);
    const dy8_12 = p12.y - p8.y;

    const l56 = Math.hypot(p6.x - p5.x, p6.y - p5.y);
    const l67 = Math.hypot(p7.x - p6.x, p7.y - p6.y);
    const l78 = Math.hypot(p8.x - p7.x, p8.y - p7.y);
    const l58 = Math.hypot(p8.x - p5.x, p8.y - p5.y);
    const idxStraightRatio = l58 / (l56 + l67 + l78 + 1e-6);

    const isUpright = (p9.y < -0.22 && p5.y < -0.22);
    const ringCurled = (p16.y > p14.y - 0.08 && p16.y > -0.68);
    const pinkyCurled = (p20.y > p18.y - 0.08 && p20.y > -0.68);

    let finalLetter = mlLetter;
    let finalConf = mlConf;

    if ((mlLetter === 'R' || mlLetter === 'U') && isUpright && ringCurled && pinkyCurled) {
        if (d8_12 < 0.23 && tipRatio < 0.44) {
            finalLetter = 'R';
            finalConf = Math.max(finalConf, 0.90);
        } else if (tipRatio >= 0.44) {
            finalLetter = 'U';
            finalConf = Math.max(finalConf, 0.90);
        }
    } else if ((mlLetter === 'K' || mlLetter === 'V') && isUpright && ringCurled && pinkyCurled) {
        if (d8_12 < 0.21 && tipRatio >= 0.44 && dy8_12 < 0.14) {
            finalLetter = 'U';
            finalConf = Math.max(finalConf, 0.89);
        } else if (dy8_12 > 0.18 || (p4.y < -0.50 && Math.min(d4_6, d4_10) < 0.19)) {
            finalLetter = 'K';
            finalConf = Math.max(finalConf, 0.91);
        } else if (p4.y > -0.46 && dy8_12 <= 0.16 && d8_12 >= 0.22) {
            finalLetter = 'V';
            finalConf = Math.max(finalConf, 0.91);
        }
    } else if (['D', 'X', 'T'].includes(mlLetter) && isUpright && ringCurled && pinkyCurled) {
        const isTrueHookX =
            idxStraightRatio < 0.915 &&
            (p6.y - p8.y) > -0.09 &&
            (p10.y - p7.y) > 0.13 &&
            p8.y < -0.72 &&
            Math.abs(p8.x - p5.x) < 0.30;

        if (p4.y < -0.53 && Math.min(d4_6, d4_10) < 0.21 && d4_6 < d4_12) {
            finalLetter = 'T';
            finalConf = Math.max(finalConf, 0.91);
        } else if (isTrueHookX) {
            finalLetter = 'X';
            finalConf = Math.max(finalConf, 0.91);
        } else if (idxStraightRatio >= 0.935 && d4_6 >= 0.20) {
            finalLetter = 'D';
            finalConf = Math.max(finalConf, 0.91);
        } else if (mlLetter === 'X' && !isTrueHookX) {
            if (Math.abs(p8.x - p5.x) >= 0.30 && idxStraightRatio >= 0.92) {
                finalLetter = 'G';
            } else if ((p6.y - p8.y) <= -0.10 || (p10.y - p7.y) <= 0.08) {
                finalLetter = 'A';
            } else {
                finalLetter = 'D';
            }
        }
    } else if ((mlLetter === 'A' || mlLetter === 'S') && isUpright && ringCurled && pinkyCurled) {
        if (
            (p6.x - p4.x) * (p4.x - p10.x) > 0.0008 &&
            p4.y < p6.y + 0.05 &&
            d4_6 < 0.16 &&
            d4_10 < 0.17
        ) {
            finalLetter = 'T';
            finalConf = Math.max(finalConf, 0.90);
        }
    }

    return {
        letter: finalLetter,
        confidence: finalConf
    };
}

export function classifyStaticSIBI(lms) {
    const fNormal = normalizeOneHand63(lms, false);
    const fFlipped = normalizeOneHand63(lms, true);
    const resNormal = evaluateSingleOrientation(fNormal);
    const resFlipped = evaluateSingleOrientation(fFlipped);
    const bestRes = resNormal.rawScore >= resFlipped.rawScore ? resNormal : resFlipped;
    return refineWithAnatomyRules(bestRes.feats63, bestRes.letter, bestRes.confidence);
}

// Dynamic letter tracking for J (pinky trajectory) and Z (index-finger trajectory)
export function detectDynamicJorZ(lms, nowMs, staticLetter) {
    const palmSize = Math.hypot(lms[9].x - lms[0].x, lms[9].y - lms[0].y) || 0.15;

    const thumbSpreadOut = Math.hypot(lms[4].x - lms[5].x, lms[4].y - lms[5].y) > palmSize * 0.92;
    const middleExtended = (lms[10].y - lms[12].y) > palmSize * 0.15;
    const ringExtended = (lms[14].y - lms[16].y) > palmSize * 0.15;
    const pinkyExtended = (lms[18].y - lms[20].y) > palmSize * 0.15;

    // Letter J: hold pose I (>= 240 ms) then track downward-curved pinky path (landmark 20)
    const isPurePoseI = (staticLetter === 'I') && !thumbSpreadOut && !middleExtended && !ringExtended;
    const isContinuingJ =
        state.jArmed &&
        !thumbSpreadOut &&
        !middleExtended &&
        (lms[0].y - lms[20].y) > palmSize * 0.20 &&
        (lms[0].y - lms[8].y) < palmSize * 0.85;

    if (isPurePoseI && !state.jArmed) {
        if (state.poseIAnchorStartMs === 0) {
            state.poseIAnchorStartMs = nowMs;
        } else if (nowMs - state.poseIAnchorStartMs >= 240) {
            state.jArmed = true;
            state.pinkyTrail = [{ x: lms[20].x, y: lms[20].y, t: nowMs }];
            state.lastPinkySeenMs = nowMs;
        }
    } else if (!isPurePoseI && !state.jArmed) {
        state.poseIAnchorStartMs = 0;
    }

    if (['Y', 'L', 'U', 'V', 'K', 'B', 'W', 'F'].includes(staticLetter) || thumbSpreadOut || middleExtended) {
        state.jArmed = false;
        state.poseIAnchorStartMs = 0;
        state.pinkyTrail = [];
    }

    if (state.jArmed) {
        if (isPurePoseI || isContinuingJ) {
            state.lastPinkySeenMs = nowMs;
            state.pinkyTrail.push({ x: lms[20].x, y: lms[20].y, t: nowMs });
        } else if (nowMs - state.lastPinkySeenMs > 280) {
            state.jArmed = false;
            state.poseIAnchorStartMs = 0;
            state.pinkyTrail = [];
        }
        state.pinkyTrail = state.pinkyTrail.filter(p => nowMs - p.t <= 1300);

        if (state.pinkyTrail.length >= 2) {
            let moveStartIdx = 0;
            for (let i = 1; i < state.pinkyTrail.length; i++) {
                const dFromFirst = Math.hypot(
                    state.pinkyTrail[i].x - state.pinkyTrail[0].x,
                    state.pinkyTrail[i].y - state.pinkyTrail[0].y
                );
                if (dFromFirst < palmSize * 0.12) {
                    moveStartIdx = i;
                } else {
                    break;
                }
            }

            const activeJTrail = state.pinkyTrail.slice(Math.max(0, moveStartIdx - 1));
            if (activeJTrail.length >= 8) {
                let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
                let idxMinY = 0, idxMaxY = 0;
                let pathLen = 0;
                for (let i = 0; i < activeJTrail.length; i++) {
                    const pt = activeJTrail[i];
                    if (pt.x < minX) minX = pt.x;
                    if (pt.x > maxX) maxX = pt.x;
                    if (pt.y < minY) { minY = pt.y; idxMinY = i; }
                    if (pt.y > maxY) { maxY = pt.y; idxMaxY = i; }
                    if (i > 0) {
                        pathLen += Math.hypot(pt.x - activeJTrail[i - 1].x, pt.y - activeJTrail[i - 1].y);
                    }
                }

                const dropY = maxY - minY;
                const spanX = maxX - minX;
                const motionDurationMs = activeJTrail[activeJTrail.length - 1].t - activeJTrail[0].t;
                const downwardProgression =
                    (idxMaxY > idxMinY) &&
                    ((maxY - activeJTrail[0].y) > palmSize * 0.24);

                if (
                    downwardProgression &&
                    motionDurationMs >= 450 &&
                    pathLen > palmSize * 0.56 &&
                    dropY > palmSize * 0.28 &&
                    spanX > palmSize * 0.20 &&
                    (dropY + spanX) > palmSize * 0.54
                ) {
                    state.jArmed = false;
                    state.poseIAnchorStartMs = 0;
                    state.pinkyTrail = [];
                    state.indexTrail = [];
                    return { status: 'locked', letter: 'J', confidence: 0.94 };
                }

                const recentPts = activeJTrail.filter(p => nowMs - p.t <= 280);
                let recentMove = 0;
                for (let i = 1; i < recentPts.length; i++) {
                    recentMove += Math.hypot(recentPts[i].x - recentPts[i - 1].x, recentPts[i].y - recentPts[i - 1].y);
                }
                if (recentMove > palmSize * 0.18 && (dropY + spanX) > palmSize * 0.24) {
                    const prog = Math.min(95, Math.round(((dropY + spanX) / (palmSize * 0.54)) * 100));
                    return { status: 'moving', letter: 'J', progress: prog, trail: activeJTrail };
                }
            }
        }
    }

    // Letter Z: hold pose D (>= 200 ms) then track zig-zag index-finger path (landmark 8)
    const isPurePoseD = (staticLetter === 'D') && !thumbSpreadOut && !middleExtended && !ringExtended;
    const isContinuingZ =
        state.zArmed &&
        !middleExtended &&
        !ringExtended &&
        !pinkyExtended &&
        (lms[12].y - lms[8].y) > palmSize * 0.14 &&
        (lms[0].y - lms[8].y) > palmSize * 0.18;

    if (isPurePoseD && !state.zArmed) {
        if (state.poseDAnchorStartMs === 0) {
            state.poseDAnchorStartMs = nowMs;
        } else if (nowMs - state.poseDAnchorStartMs >= 200) {
            state.zArmed = true;
            state.indexTrail = [{ x: lms[8].x, y: lms[8].y, t: nowMs }];
            state.lastIndexSeenMs = nowMs;
        }
    } else if (!isPurePoseD && !state.zArmed) {
        state.poseDAnchorStartMs = 0;
    }

    if (middleExtended || ringExtended || pinkyExtended || ['B', 'W', 'F', 'U', 'V', 'K', 'R', 'Y', 'I'].includes(staticLetter)) {
        state.zArmed = false;
        state.poseDAnchorStartMs = 0;
        state.indexTrail = [];
    }

    if (state.zArmed) {
        if (isPurePoseD || isContinuingZ) {
            state.lastIndexSeenMs = nowMs;
            state.indexTrail.push({ x: lms[8].x, y: lms[8].y, t: nowMs });
        } else if (nowMs - state.lastIndexSeenMs > 420) {
            state.zArmed = false;
            state.poseDAnchorStartMs = 0;
            state.indexTrail = [];
        }
        state.indexTrail = state.indexTrail.filter(p => nowMs - p.t <= 1800);

        if (state.indexTrail.length >= 2) {
            let moveStartIdx = 0;
            for (let i = 1; i < state.indexTrail.length; i++) {
                const dFromFirst = Math.hypot(
                    state.indexTrail[i].x - state.indexTrail[0].x,
                    state.indexTrail[i].y - state.indexTrail[0].y
                );
                if (dFromFirst < palmSize * 0.11) {
                    moveStartIdx = i;
                } else {
                    break;
                }
            }

            const activeZTrail = state.indexTrail.slice(Math.max(0, moveStartIdx - 1));
            if (activeZTrail.length >= 7) {
                let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
                let idxMinY = 0, idxMaxY = 0;
                let pathLen = 0;
                for (let i = 0; i < activeZTrail.length; i++) {
                    const pt = activeZTrail[i];
                    if (pt.x < minX) minX = pt.x;
                    if (pt.x > maxX) maxX = pt.x;
                    if (pt.y < minY) { minY = pt.y; idxMinY = i; }
                    if (pt.y > maxY) { maxY = pt.y; idxMaxY = i; }
                    if (i > 0) {
                        pathLen += Math.hypot(pt.x - activeZTrail[i - 1].x, pt.y - activeZTrail[i - 1].y);
                    }
                }

                const spanX = maxX - minX;
                const spanY = maxY - minY;
                const motionDurationMs = activeZTrail[activeZTrail.length - 1].t - activeZTrail[0].t;

                let reversals = 0;
                let dir = 0;
                let anchorX = activeZTrail[0].x;
                const revThresh = palmSize * 0.12;
                for (let i = 1; i < activeZTrail.length; i++) {
                    const x = activeZTrail[i].x;
                    const dx = x - anchorX;
                    if (dir === 0) {
                        if (Math.abs(dx) >= revThresh) {
                            dir = dx > 0 ? 1 : -1;
                            anchorX = x;
                        }
                    } else if (dir === 1) {
                        if (x > anchorX) anchorX = x;
                        else if (anchorX - x >= revThresh) {
                            reversals += 1;
                            dir = -1;
                            anchorX = x;
                        }
                    } else if (dir === -1) {
                        if (x < anchorX) anchorX = x;
                        else if (x - anchorX >= revThresh) {
                            reversals += 1;
                            dir = 1;
                            anchorX = x;
                        }
                    }
                }

                const downwardProgression =
                    ((maxY - activeZTrail[0].y) > palmSize * 0.12) ||
                    (idxMaxY > idxMinY && spanY > palmSize * 0.14);
                const hasIntentionalZShape =
                    (reversals >= 1 && spanX > palmSize * 0.20 && spanY > palmSize * 0.12) ||
                    (spanX > palmSize * 0.22 && spanY > palmSize * 0.15 && (spanX + spanY) > palmSize * 0.44);

                if (
                    downwardProgression &&
                    hasIntentionalZShape &&
                    motionDurationMs >= 420 &&
                    pathLen > palmSize * 0.48 &&
                    spanX > palmSize * 0.20 &&
                    spanY > palmSize * 0.12
                ) {
                    state.zArmed = false;
                    state.poseDAnchorStartMs = 0;
                    state.indexTrail = [];
                    state.pinkyTrail = [];
                    return { status: 'locked', letter: 'Z', confidence: 0.94 };
                }

                const recentPts = activeZTrail.filter(p => nowMs - p.t <= 280);
                let recentMove = 0;
                for (let i = 1; i < recentPts.length; i++) {
                    recentMove += Math.hypot(recentPts[i].x - recentPts[i - 1].x, recentPts[i].y - recentPts[i - 1].y);
                }
                if (recentMove > palmSize * 0.15 && (spanX > palmSize * 0.16 || (spanX + spanY) > palmSize * 0.22)) {
                    const prog = Math.min(95, Math.round(((spanX + spanY) / (palmSize * 0.44)) * 100));
                    return { status: 'moving', letter: 'Z', progress: prog, trail: activeZTrail };
                }
            }
        }
    }

    return null;
}
