/**
 * Ultimate Tic-Tac-Toe — Web Dashboard Client
 * Communicates with the Flask backend to play against the AlphaZero AI or another human online.
 * Visualizes the AI's thinking in real-time.
 */

// ── State ────────────────────────────────────────────────────────────────

let gameState = null;
let humanPlayer = 1;
let difficulty = 'medium';
let isThinking = false;
let gameActive = false;
let currentAnalysis = null;
let vizMode = 'none'; // 'none', 'visits', 'policy', 'qvalue', 'opponent'
let analysisRequestVersion = 0;
let analysisAbortController = null;

// Multiplayer / Online state
let gameMode = 'ai'; // 'ai' or 'online'
let socket = null;
let roomId = null;
let playerRole = 1; // 1 = X (first player), -1 = O (second player), 0 = spectator

// ── Keypad Mapping ───────────────────────────────────────────────────────
// Array index (row-major, 0=top-left) → numpad label (7=top-left, 1=bottom-left)
const IDX_TO_KEYPAD = [7, 8, 9, 4, 5, 6, 1, 2, 3];

function keypadLabel(subBoard, cell) {
    return `${IDX_TO_KEYPAD[subBoard]}·${IDX_TO_KEYPAD[cell]}`;
}

function keypadBoard(subBoard) {
    return IDX_TO_KEYPAD[subBoard];
}

// ── DOM References ───────────────────────────────────────────────────────

const boardEl = document.getElementById('board');
const statusText = document.getElementById('status-text');
const statusIndicator = document.getElementById('status-indicator');
const evalPctHuman = document.getElementById('eval-pct-human');
const evalPctAi = document.getElementById('eval-pct-ai');
const evalPctDraw = document.getElementById('eval-pct-draw');
const evalCalibrationStatus = document.getElementById('eval-calibration-status');
const evalBestHuman = document.getElementById('eval-best-human');
const evalBestAi = document.getElementById('eval-best-ai');
const evalBarFill = document.getElementById('eval-bar-fill');
const scoreMarginValue = document.getElementById('score-margin-value');
const simsValue = document.getElementById('sims-value');
const ownershipGrid = document.getElementById('ownership-grid');
const topMovesList = document.getElementById('top-moves-list');
const resultOverlay = document.getElementById('result-overlay');
const resultIcon = document.getElementById('result-icon');
const resultTitle = document.getElementById('result-title');
const resultSubtitle = document.getElementById('result-subtitle');

// Multiplayer DOM References
const btnMultiplayer = document.getElementById('btn-multiplayer');
const shareBar = document.getElementById('share-bar');
const shareUrl = document.getElementById('share-url');
const btnCopyUrl = document.getElementById('btn-copy-url');
const roomDisplay = document.getElementById('room-display');

const waitingOverlay = document.getElementById('waiting-overlay');
const waitingShareUrl = document.getElementById('waiting-share-url');
const btnWaitingCopyUrl = document.getElementById('btn-waiting-copy-url');
const btnCancelWaiting = document.getElementById('btn-cancel-waiting');
const difficultySelector = document.getElementById('difficulty-selector');
const modelInfo = document.getElementById('model-info');

// ── Initialization ───────────────────────────────────────────────────────

document.getElementById('btn-new-game').addEventListener('click', () => {
    resetToAIMode();
    startNewGame();
});

document.getElementById('btn-play-again').addEventListener('click', () => {
    hideResult();
    if (gameMode === 'online') {
        startMultiplayerGame(null); // start a new room
    } else {
        startNewGame();
    }
});

btnMultiplayer.addEventListener('click', () => {
    startMultiplayerGame(null);
});

// Copy link listeners
const copyLinkFn = (inputEl) => {
    inputEl.select();
    inputEl.setSelectionRange(0, 99999); // For mobile devices
    navigator.clipboard.writeText(inputEl.value).then(() => {
        const activeBtn = document.activeElement;
        const originalText = activeBtn.textContent;
        activeBtn.textContent = 'Copied!';
        setTimeout(() => {
            activeBtn.textContent = originalText;
        }, 2000);
    }).catch(err => {
        console.error('Failed to copy text: ', err);
    });
};

btnCopyUrl.addEventListener('click', () => copyLinkFn(shareUrl));
btnWaitingCopyUrl.addEventListener('click', () => copyLinkFn(waitingShareUrl));
btnCancelWaiting.addEventListener('click', cancelWaiting);

// Difficulty buttons
document.querySelectorAll('.diff-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        document.querySelectorAll('.diff-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        difficulty = btn.dataset.diff;
    });
});

// Visualization toggle buttons
document.querySelectorAll('.viz-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        document.querySelectorAll('.viz-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        vizMode = btn.dataset.mode;
        renderHeatmap();
    });
});

buildBoardDOM();
buildOwnershipGrid();

// Check if joining from a room link
window.addEventListener('DOMContentLoaded', () => {
    loadModelInfo();
    const urlParams = new URLSearchParams(window.location.search);
    const roomParam = urlParams.get('room');
    if (roomParam) {
        startMultiplayerGame(roomParam);
    }
});

async function loadModelInfo() {
    try {
        const response = await fetch('/api/model_info');
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const info = await response.json();
        const architecture = info.architecture === 'transformer'
            ? 'Lightweight Transformer'
            : 'Residual CNN';
        const calibration = info.wdl_calibrated
            ? 'calibrated W/D/L'
            : 'uncalibrated W/D/L';
        const releaseStatus = info.release_status === 'accepted'
            ? 'accepted release'
            : 'experimental portfolio trial';
        modelInfo.textContent = [
            architecture,
            `${info.channels}ch × ${info.layers} layers`,
            `iteration ${info.iteration}`,
            `${Number(info.parameters).toLocaleString()} parameters`,
            calibration,
            releaseStatus,
        ].join(' · ');
    } catch (error) {
        console.error('Could not load model information', error);
        modelInfo.textContent = 'Self-play AI · model information unavailable';
    }
}

// ── Board Construction ───────────────────────────────────────────────────

function buildBoardDOM() {
    boardEl.innerHTML = '';
    for (let sb = 0; sb < 9; sb++) {
        const subBoard = document.createElement('div');
        subBoard.className = 'sub-board';
        subBoard.id = `sb-${sb}`;

        for (let cell = 0; cell < 9; cell++) {
            const cellEl = document.createElement('div');
            cellEl.className = 'cell';
            cellEl.id = `cell-${sb}-${cell}`;
            cellEl.dataset.sb = sb;
            cellEl.dataset.cell = cell;
            cellEl.addEventListener('click', () => onCellClick(sb, cell));

            // Heatmap overlay element
            const hm = document.createElement('div');
            hm.className = 'cell-heatmap';
            hm.id = `hm-${sb}-${cell}`;
            const hmVal = document.createElement('span');
            hmVal.className = 'hm-val';
            hm.appendChild(hmVal);
            cellEl.appendChild(hm);

            subBoard.appendChild(cellEl);
        }

        boardEl.appendChild(subBoard);
    }
}

function buildOwnershipGrid() {
    ownershipGrid.innerHTML = '';
    for (let i = 0; i < 9; i++) {
        const cell = document.createElement('div');
        cell.className = 'own-cell';
        cell.id = `own-${i}`;
        const val = document.createElement('span');
        val.className = 'own-val';
        val.textContent = '—';
        cell.appendChild(val);
        ownershipGrid.appendChild(cell);
    }
}

// ── AI Game (REST API) ───────────────────────────────────────────────────

async function startNewGame() {
    invalidatePendingAnalysis();
    setStatus('Starting new game...', '');
    currentAnalysis = null;
    try {
        const res = await fetch('/api/new_game', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ difficulty, human_player: humanPlayer }),
        });
        const data = await res.json();
        gameState = data;
        gameActive = true;
        renderBoard();
        renderHeatmap();
        resetAnalysisPanel();
        setStatus('Your turn — place X', 'your-turn');
    } catch (err) {
        setStatus('Error connecting to server', '');
        console.error(err);
    }
}

async function sendMove(move, stateToSend) {
    if (isThinking || !gameActive) return;

    invalidatePendingAnalysis();
    isThinking = true;
    setStatus('AI is thinking…', 'ai-turn');
    const moveDifficulty = difficulty;

    try {
        const res = await fetch('/api/move', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ state: stateToSend, move, difficulty: moveDifficulty }),
        });

        if (!res.ok) {
            const err = await res.json();
            console.error('Move error:', err);
            isThinking = false;
            setStatus('Your turn — place X', 'your-turn');
            return;
        }

        const data = await res.json();
        gameState = data;

        // The AI is done thinking, we have the new state!
        isThinking = false;

        // Store analysis
        if (data.analysis) {
            currentAnalysis = data.analysis;
            const refinementTarget = data.analysis.is_preview
                ? data.analysis.target_sims
                : null;
            updateAnalysisPanel(data.analysis, refinementTarget);
        }

        renderBoard();
        renderHeatmap();

        // Highlight AI's last move
        if (data.ai_move !== undefined) {
            const aiSb = Math.floor(data.ai_move / 9);
            const aiCell = data.ai_move % 9;
            const aiCellEl = document.getElementById(`cell-${aiSb}-${aiCell}`);
            if (aiCellEl) aiCellEl.classList.add('ai-last-move');
        }

        // Check game over
        if (data.is_terminal) {
            gameActive = false;
            setTimeout(() => showResult(data.winner), 600);
            setStatus('Game over', 'game-over');
        } else {
            const boardHint = gameState.active_sub_board === -1
                ? 'any board'
                : `board ${keypadBoard(gameState.active_sub_board)}`;
            setStatus(`Your turn — play in ${boardHint}`, 'your-turn');

            if (data.analysis && data.analysis.is_preview) {
                void refineAnalysis(data, moveDifficulty);
            }
        }
    } catch (err) {
        console.error('Network error:', err);
        setStatus('Connection error — try again', '');
        isThinking = false; // ensure we reset if there's a network error
    }
}

function invalidatePendingAnalysis() {
    analysisRequestVersion += 1;
    if (analysisAbortController) {
        analysisAbortController.abort();
        analysisAbortController = null;
    }
}

function apiState(state) {
    return {
        cells: state.cells,
        sub_board_results: state.sub_board_results,
        active_sub_board: state.active_sub_board,
        current_player: state.current_player,
        move_count: state.move_count,
        is_terminal: state.is_terminal,
        winner: state.winner,
    };
}

function positionKey(state) {
    if (!state) return '';
    return JSON.stringify([
        state.cells,
        state.sub_board_results,
        state.active_sub_board,
        state.current_player,
        state.move_count,
        state.is_terminal,
        state.winner,
    ]);
}

async function refineAnalysis(state, analysisDifficulty) {
    const requestedPosition = positionKey(state);
    const requestVersion = ++analysisRequestVersion;
    const controller = new AbortController();
    analysisAbortController = controller;

    try {
        const response = await fetch('/api/analyze', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                state: apiState(state),
                difficulty: analysisDifficulty,
            }),
            signal: controller.signal,
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();

        if (
            requestVersion !== analysisRequestVersion
            || requestedPosition !== positionKey(gameState)
            || gameMode !== 'ai'
            || !gameActive
        ) {
            return;
        }

        currentAnalysis = data.analysis;
        updateAnalysisPanel(data.analysis);
        renderHeatmap();
    } catch (error) {
        if (error.name !== 'AbortError') {
            console.error('Could not refine analysis', error);
            if (requestVersion === analysisRequestVersion && currentAnalysis) {
                updateAnalysisPanel(currentAnalysis);
            }
        }
    } finally {
        if (requestVersion === analysisRequestVersion) {
            analysisAbortController = null;
        }
    }
}

// ── Multiplayer (Socket.IO) ───────────────────────────────────────────────

function startMultiplayerGame(roomToJoin = null) {
    // Clean up current game
    invalidatePendingAnalysis();
    hideResult();
    resetAnalysisPanel();
    if (socket) {
        socket.disconnect();
    }

    gameMode = 'online';
    gameActive = false;
    isThinking = false;
    currentAnalysis = null;

    difficultySelector.style.display = 'none'; // Hide difficulty in multiplayer
    setStatus('Connecting to game server...', '');

    // Connect to WebSockets exclusively to avoid load balancer long-polling issues across instances
    socket = io({ transports: ['websocket'] });

    setupSocketListeners();

    socket.emit('join', { room_id: roomToJoin });
}

function setupSocketListeners() {
    socket.on('room_joined', (data) => {
        roomId = data.room_id;
        playerRole = data.role;
        gameState = data.state;

        // Update URL
        const newUrl = window.location.origin + window.location.pathname + '?room=' + roomId;
        window.history.replaceState({ path: newUrl }, '', newUrl);

        // Update share link UIs
        shareUrl.value = newUrl;
        waitingShareUrl.value = newUrl;
        roomDisplay.textContent = roomId;
        shareBar.style.display = 'flex';

        renderBoard();

        // Check if waiting for second player
        if (playerRole === 1 && !data.player_o_present) {
            waitingOverlay.style.display = 'flex';
            setStatus('Waiting for opponent to join...', '');
        } else {
            waitingOverlay.style.display = 'none';
            updateOnlineStatus();
        }
    });

    socket.on('player_joined', (data) => {
        // Another player joined
        if (playerRole === 1 && data.role === -1) {
            waitingOverlay.style.display = 'none';
        }
    });

    socket.on('game_ready', (data) => {
        waitingOverlay.style.display = 'none';
        gameState = data.state;
        gameActive = true;
        renderBoard();
        updateOnlineStatus();
    });

    socket.on('state_update', (data) => {
        gameState = data.state;
        renderBoard();

        // Highlight last move
        if (data.last_move !== undefined) {
            const sb = Math.floor(data.last_move / 9);
            const cell = data.last_move % 9;
            const cellEl = document.getElementById(`cell-${sb}-${cell}`);
            if (cellEl) cellEl.classList.add('ai-last-move'); // Use same class for highlight
        }

        if (gameState.is_terminal) {
            gameActive = false;
            setTimeout(() => showResult(gameState.winner), 600);
            setStatus('Game over', 'game-over');
        } else {
            updateOnlineStatus();
        }
    });

    socket.on('player_left', (data) => {
        gameActive = false;
        if (data.role === 1) {
            setStatus('Player X disconnected. Waiting...', '');
        } else {
            setStatus('Player O disconnected. Waiting...', '');
        }
    });

    socket.on('error', (data) => {
        alert(data.message);
    });
}

function updateOnlineStatus() {
    if (!gameState) return;

    if (playerRole === 0) {
        const nextPlayer = gameState.current_player === 1 ? 'X' : 'O';
        setStatus(`Spectating — Turn: Player ${nextPlayer}`, '');
        return;
    }

    const isMyTurn = gameState.current_player === playerRole;
    const boardHint = gameState.active_sub_board === -1
        ? 'any board'
        : `board ${keypadBoard(gameState.active_sub_board)}`;

    if (isMyTurn) {
        setStatus(`Your turn (${playerRole === 1 ? 'X' : 'O'}) — play in ${boardHint}`, 'your-turn');
    } else {
        setStatus(`Opponent's turn (${playerRole === 1 ? 'O' : 'X'}) — thinking...`, 'ai-turn');
    }
}

function cancelWaiting() {
    waitingOverlay.style.display = 'none';
    resetToAIMode();
    startNewGame();
}

function resetToAIMode() {
    if (socket) {
        socket.disconnect();
        socket = null;
    }
    gameMode = 'ai';
    roomId = null;
    shareBar.style.display = 'none';
    difficultySelector.style.display = 'flex';
    
    // Clear room param from URL
    const cleanUrl = window.location.origin + window.location.pathname;
    window.history.replaceState({ path: cleanUrl }, '', cleanUrl);
}

// ── Event Handlers ───────────────────────────────────────────────────────

function onCellClick(sb, cell) {
    if (!gameActive || isThinking) return;
    if (!gameState) return;

    const move = sb * 9 + cell;
    if (!gameState.legal_moves.includes(move)) return;

    if (gameMode === 'ai') {
        const stateToSend = JSON.parse(JSON.stringify(gameState));

        // Optimistically render human move on UI
        gameState.cells[sb][cell] = humanPlayer;
        gameState.legal_moves = [];
        renderBoard();

        sendMove(move, stateToSend);
    } else if (gameMode === 'online') {
        // Verify it is our turn
        if (gameState.current_player !== playerRole) return;

        // Optimistically render my move locally to make it feel fast
        gameState.cells[sb][cell] = playerRole;
        gameState.legal_moves = [];
        renderBoard();

        socket.emit('make_move', { room_id: roomId, move: move });
    }
}

// ── Rendering ────────────────────────────────────────────────────────────

function renderBoard() {
    if (!gameState) return;

    const legalSet = new Set(gameState.legal_moves || []);
    const activeSb = gameState.active_sub_board;

    // Check if it is currently the client's turn to play
    const isMyTurn = (gameMode === 'ai' && !isThinking) || (gameMode === 'online' && gameState.current_player === playerRole);

    for (let sb = 0; sb < 9; sb++) {
        const subBoardEl = document.getElementById(`sb-${sb}`);
        const sbResult = gameState.sub_board_results[sb];

        subBoardEl.className = 'sub-board';

        const oldOverlay = subBoardEl.querySelector('.sub-board-overlay');
        if (oldOverlay) oldOverlay.remove();

        if (sbResult === 1) {
            subBoardEl.classList.add('won-p1');
            addSubBoardOverlay(subBoardEl, '✕', 'p1');
        } else if (sbResult === -1) {
            subBoardEl.classList.add('won-p2');
            addSubBoardOverlay(subBoardEl, '○', 'p2');
        } else if (sbResult === 2) {
            subBoardEl.classList.add('drawn');
            addSubBoardOverlay(subBoardEl, '—', 'draw');
        } else if (!gameState.is_terminal && gameActive && isMyTurn) {
            if (activeSb === -1) {
                subBoardEl.classList.add('active');
            } else if (activeSb === sb) {
                subBoardEl.classList.add('active-single');
            }
        }

        for (let cell = 0; cell < 9; cell++) {
            const cellEl = document.getElementById(`cell-${sb}-${cell}`);
            const val = gameState.cells[sb][cell];
            const move = sb * 9 + cell;

            // Reset but preserve heatmap child
            cellEl.className = 'cell';
            // Remove text nodes but keep heatmap
            for (let i = cellEl.childNodes.length - 1; i >= 0; i--) {
                const child = cellEl.childNodes[i];
                if (child.nodeType === Node.TEXT_NODE) {
                    cellEl.removeChild(child);
                }
            }

            if (val === 1) {
                cellEl.classList.add('p1');
                cellEl.insertBefore(document.createTextNode('✕'), cellEl.firstChild);
            } else if (val === -1) {
                cellEl.classList.add('p2');
                cellEl.insertBefore(document.createTextNode('○'), cellEl.firstChild);
            } else if (legalSet.has(move) && gameActive && isMyTurn) {
                cellEl.classList.add('playable');
            }
        }
    }
}

function addSubBoardOverlay(parentEl, text, cls) {
    if (parentEl.querySelector('.sub-board-overlay')) return;
    const overlay = document.createElement('div');
    overlay.className = `sub-board-overlay ${cls}`;
    overlay.textContent = text;
    parentEl.appendChild(overlay);
}

// ── Heatmap Rendering ────────────────────────────────────────────────────

function renderHeatmap() {
    if (!currentAnalysis || vizMode === 'none') {
        clearHeatmap();
        return;
    }

    const a = currentAnalysis;
    let values;
    let colorFn;
    let labelFn;

    switch (vizMode) {
        case 'visits':
            values = a.mcts_visits;
            const maxVisits = Math.max(...values, 1);
            colorFn = (v) => {
                const intensity = v / maxVisits;
                return `rgba(17, 138, 178, ${intensity * 0.7})`;
            };
            labelFn = (v) => v > 0 ? v.toString() : '';
            break;

        case 'policy':
            values = a.policy_probs;
            const maxPolicy = Math.max(...values, 0.001);
            colorFn = (v) => {
                const intensity = v / maxPolicy;
                return `rgba(6, 214, 160, ${intensity * 0.65})`;
            };
            labelFn = (v) => v > 0.01 ? (v * 100).toFixed(0) + '%' : '';
            break;

        case 'qvalue':
            values = a.mcts_q_values;
            const minQVisits = a.min_q_display_visits || 10;
            colorFn = (v, idx) => {
                // Sparse Q means are dominated by one or two leaf evaluations.
                if (a.mcts_visits[idx] < minQVisits) return 'transparent';
                // Q-value: positive = good for current player, negative = bad
                if (v > 0) {
                    return `rgba(6, 214, 160, ${Math.min(Math.abs(v), 1) * 0.65})`;
                } else {
                    return `rgba(239, 71, 111, ${Math.min(Math.abs(v), 1) * 0.65})`;
                }
            };
            labelFn = (v, idx) => {
                if (a.mcts_visits[idx] < minQVisits) return '';
                return v >= 0 ? '+' + v.toFixed(2) : v.toFixed(2);
            };
            break;

        case 'opponent':
            values = a.opp_policy_probs;
            const maxOpp = Math.max(...values, 0.001);
            colorFn = (v) => {
                const intensity = v / maxOpp;
                return `rgba(239, 71, 111, ${intensity * 0.6})`;
            };
            labelFn = (v) => v > 0.01 ? (v * 100).toFixed(0) + '%' : '';
            break;

        default:
            clearHeatmap();
            return;
    }

    for (let sb = 0; sb < 9; sb++) {
        for (let cell = 0; cell < 9; cell++) {
            const idx = sb * 9 + cell;
            const hm = document.getElementById(`hm-${sb}-${cell}`);
            if (!hm) continue;

            const val = values[idx];
            const color = typeof colorFn === 'function'
                ? colorFn(val, idx)
                : 'transparent';
            const label = typeof labelFn === 'function'
                ? labelFn(val, idx)
                : '';

            hm.style.background = color;
            hm.style.opacity = '1';
            const valEl = hm.querySelector('.hm-val');
            if (valEl) valEl.textContent = label;
        }
    }
}

function clearHeatmap() {
    for (let sb = 0; sb < 9; sb++) {
        for (let cell = 0; cell < 9; cell++) {
            const hm = document.getElementById(`hm-${sb}-${cell}`);
            if (!hm) continue;
            hm.style.background = 'transparent';
            hm.style.opacity = '0';
            const valEl = hm.querySelector('.hm-val');
            if (valEl) valEl.textContent = '';
        }
    }
}

// ── Analysis Panel ───────────────────────────────────────────────────────

function roundedWdlPercentages(wdl) {
    const values = [wdl.win, wdl.draw, wdl.loss].map((value) =>
        Number.isFinite(value) && value >= 0 ? value : 0
    );
    const total = values.reduce((sum, value) => sum + value, 0);
    const normalized = total > 0
        ? values.map((value) => value / total)
        : [0.5, 0.0, 0.5];
    const scaled = normalized.map((value) => value * 100);
    const rounded = scaled.map(Math.floor);
    let remainder = 100 - rounded.reduce((sum, value) => sum + value, 0);
    const order = [0, 1, 2].sort(
        (left, right) => (scaled[right] - rounded[right]) - (scaled[left] - rounded[left])
    );
    for (let index = 0; index < remainder; index += 1) {
        rounded[order[index % order.length]] += 1;
    }
    return { win: rounded[0], draw: rounded[1], loss: rounded[2] };
}

function updateAnalysisPanel(analysis, refinementTarget = null) {
    // Analysis is from the HUMAN's perspective (current player).  W/D/L are
    // separate outcomes; a draw is never assigned to either side's win rate.
    const wdl = analysis.wdl_probs || { win: 0.5, draw: 0.0, loss: 0.5 };
    const percentages = roundedWdlPercentages(wdl);
    const humanWinPct = percentages.win;
    const drawPct = percentages.draw;
    const aiWinPct = percentages.loss;

    // Dual eval columns
    evalPctHuman.textContent = humanWinPct + '%';
    evalPctAi.textContent = aiWinPct + '%';
    evalPctDraw.textContent = drawPct + '%';
    const calibrationLabels = {
        temperature_scaled: 'Temp-scaled',
        uncalibrated: 'Uncalibrated',
        legacy_migrated_uncalibrated: 'Legacy estimate',
    };
    const estimateLabel = calibrationLabels[analysis.calibration_status] || 'Uncalibrated';
    const sourceLabel = analysis.evaluation_source === 'mcts_recommended_move'
        ? `${analysis.total_sims} sims`
        : 'raw head';
    const refinementLabel = refinementTarget && refinementTarget > analysis.total_sims
        ? ` · refining to ${Number(refinementTarget).toLocaleString()}…`
        : '';
    evalCalibrationStatus.textContent = `${estimateLabel} · ${sourceLabel}${refinementLabel}`;

    // The balance bar is expected score only; the percentages above remain W/D/L.
    const expectedScorePct = humanWinPct + drawPct / 2;
    const barPct = Math.max(5, Math.min(95, expectedScorePct));
    evalBarFill.style.height = barPct + '%';
    if (expectedScorePct > 55) {
        evalBarFill.style.background = 'linear-gradient(0deg, var(--cyan), rgba(6, 214, 160, 0.5))';
    } else if (expectedScorePct < 45) {
        evalBarFill.style.background = 'linear-gradient(0deg, var(--magenta), rgba(239, 71, 111, 0.5))';
    } else {
        evalBarFill.style.background = 'linear-gradient(0deg, var(--cyan), var(--gold))';
    }

    // Best move for human = top MCTS move (highest visits in human-perspective analysis)
    if (analysis.top_moves && analysis.top_moves.length > 0) {
        const best = analysis.top_moves[0];
        evalBestHuman.textContent = keypadLabel(best.sub_board, best.cell);
    } else {
        evalBestHuman.textContent = '—';
    }

    // AI's likely response = opponent policy head (what the model predicts AI will play)
    if (analysis.opp_policy_probs) {
        let bestOppIdx = 0;
        let bestOppVal = -1;
        for (let i = 0; i < 81; i++) {
            if (analysis.opp_policy_probs[i] > bestOppVal) {
                bestOppVal = analysis.opp_policy_probs[i];
                bestOppIdx = i;
            }
        }
        const oppSb = Math.floor(bestOppIdx / 9);
        const oppCell = bestOppIdx % 9;
        evalBestAi.textContent = keypadLabel(oppSb, oppCell);
    } else {
        evalBestAi.textContent = '—';
    }

    // Score margin
    const margin = analysis.score_margin;
    const marginEl = scoreMarginValue;
    marginEl.textContent = (margin >= 0 ? '+' : '') + margin.toFixed(3);
    marginEl.style.color = margin > 0.05 ? 'var(--cyan)' : margin < -0.05 ? 'var(--magenta)' : 'var(--text-secondary)';

    // Sims
    simsValue.textContent = analysis.total_sims.toLocaleString();

    // Ownership map
    updateOwnership(analysis.ownership);

    // Top moves
    updateTopMoves(analysis.top_moves, analysis.min_q_display_visits);
}

function resetAnalysisPanel() {
    evalPctHuman.textContent = '50%';
    evalPctAi.textContent = '50%';
    evalPctDraw.textContent = '0%';
    evalCalibrationStatus.textContent = 'Uncalibrated';
    evalBestHuman.textContent = '—';
    evalBestAi.textContent = '—';
    evalBarFill.style.height = '50%';
    evalBarFill.style.background = 'linear-gradient(0deg, var(--cyan), var(--gold))';
    scoreMarginValue.textContent = '0.000';
    scoreMarginValue.style.color = 'var(--text-secondary)';
    simsValue.textContent = '—';
    topMovesList.innerHTML = '';

    for (let i = 0; i < 9; i++) {
        const cell = document.getElementById(`own-${i}`);
        if (cell) {
            cell.style.background = 'rgba(255, 255, 255, 0.03)';
            const val = cell.querySelector('.own-val');
            if (val) val.textContent = '—';
        }
    }
}

function updateOwnership(ownership) {
    if (!ownership || ownership.length < 9) return;

    for (let i = 0; i < 9; i++) {
        const cell = document.getElementById(`own-${i}`);
        if (!cell) continue;
        const val = cell.querySelector('.own-val');

        const o = ownership[i]; // 0..1 range, where 0.5 = contested

        // Check if sub-board is already decided
        if (gameState && gameState.sub_board_results[i] !== 0) {
            const result = gameState.sub_board_results[i];
            if (result === 1) {
                cell.style.background = 'rgba(6, 214, 160, 0.2)';
                if (val) val.textContent = '✕';
                val.style.color = 'var(--cyan)';
            } else if (result === -1) {
                cell.style.background = 'rgba(239, 71, 111, 0.2)';
                if (val) val.textContent = '○';
                val.style.color = 'var(--magenta)';
            } else {
                cell.style.background = 'rgba(255, 255, 255, 0.05)';
                if (val) val.textContent = '—';
                val.style.color = 'var(--text-dim)';
            }
            continue;
        }

        // Map ownership value to color
        if (o > 0.55) {
            const pctText = Math.round(o * 100);
            cell.style.background = `rgba(6, 214, 160, ${(o - 0.5) * 0.8})`;
            if (val) {
                val.textContent = pctText + '%';
                val.style.color = 'var(--cyan)';
            }
        } else if (o < 0.45) {
            const pctText = Math.round((1 - o) * 100); // Display the AI's probability!
            cell.style.background = `rgba(239, 71, 111, ${(0.5 - o) * 0.8})`;
            if (val) {
                val.textContent = pctText + '%';
                val.style.color = 'var(--magenta)';
            }
        } else {
            const pctText = Math.round(o * 100);
            cell.style.background = 'rgba(255, 255, 255, 0.05)';
            if (val) {
                val.textContent = pctText + '%';
                val.style.color = 'var(--text-primary)';
            }
        }
    }
}

function updateTopMoves(topMoves, minQDisplayVisits = 10) {
    topMovesList.innerHTML = '';
    if (!topMoves || topMoves.length === 0) return;

    const maxPct = Math.max(...topMoves.map(m => m.pct), 1);

    topMoves.forEach((m, idx) => {
        const row = document.createElement('div');
        row.className = 'top-move-row';

        // Coordinate
        const coord = document.createElement('span');
        coord.className = 'top-move-coord';
        coord.textContent = keypadLabel(m.sub_board, m.cell);

        // Bar + percentage
        const barWrap = document.createElement('div');
        barWrap.className = 'top-move-bar-wrap';

        const bar = document.createElement('div');
        bar.className = 'top-move-bar';
        const fill = document.createElement('div');
        fill.className = `top-move-bar-fill rank-${idx}`;
        fill.style.width = (m.pct / maxPct * 100) + '%';
        bar.appendChild(fill);

        const pct = document.createElement('span');
        pct.className = 'top-move-pct';
        pct.textContent = m.pct + '%';

        barWrap.appendChild(bar);
        barWrap.appendChild(pct);

        // Q-Value
        const qVal = document.createElement('span');
        qVal.className = 'top-move-q';
        if (m.visits < minQDisplayVisits) {
            qVal.textContent = `n=${m.visits}`;
            qVal.classList.add('low-sample');
            qVal.title = `Q hidden until ${minQDisplayVisits} visits`;
        } else {
            const q = Number.isFinite(m.q_value) ? m.q_value : 0;
            qVal.textContent = (q >= 0 ? '+' : '') + q.toFixed(3);
            qVal.style.color = q > 0.05 ? 'var(--cyan)' : q < -0.05 ? 'var(--magenta)' : 'var(--text-dim)';
        }

        // Prior
        const prior = document.createElement('span');
        prior.className = 'top-move-prior';
        prior.textContent = ((m.prior || 0) * 100).toFixed(1) + '%';

        row.appendChild(coord);
        row.appendChild(barWrap);
        row.appendChild(qVal);
        row.appendChild(prior);

        // Hover: highlight cell on board
        row.addEventListener('mouseenter', () => {
            const cellEl = document.getElementById(`cell-${m.sub_board}-${m.cell}`);
            if (cellEl) cellEl.style.outline = '2px solid var(--gold)';
        });
        row.addEventListener('mouseleave', () => {
            const cellEl = document.getElementById(`cell-${m.sub_board}-${m.cell}`);
            if (cellEl) cellEl.style.outline = '';
        });

        topMovesList.appendChild(row);
    });
}

// ── Status ───────────────────────────────────────────────────────────────

function setStatus(text, indicatorClass) {
    statusText.textContent = text;
    statusIndicator.className = 'status-indicator';
    if (indicatorClass) statusIndicator.classList.add(indicatorClass);
}

// ── Game Result ──────────────────────────────────────────────────────────

function showResult(winner) {
    if (gameMode === 'online') {
        if (winner === playerRole) {
            resultIcon.textContent = '🎉';
            resultTitle.textContent = 'You Win!';
            resultTitle.style.color = 'var(--cyan)';
            resultSubtitle.textContent = 'Incredible job! You defeated your opponent.';
        } else if (winner === -playerRole) {
            resultIcon.textContent = '💀';
            resultTitle.textContent = 'Opponent Wins';
            resultTitle.style.color = 'var(--magenta)';
            resultSubtitle.textContent = 'The opponent took the board. Better luck next time!';
        } else {
            resultIcon.textContent = '🤝';
            resultTitle.textContent = 'Draw';
            resultTitle.style.color = 'var(--gold)';
            resultSubtitle.textContent = 'A hard-fought tie!';
        }
    } else {
        if (winner === humanPlayer) {
            resultIcon.textContent = '🎉';
            resultTitle.textContent = 'You Win!';
            resultTitle.style.color = 'var(--cyan)';
            resultSubtitle.textContent = 'Incredible — you beat the AlphaZero agent!';
        } else if (winner === -humanPlayer) {
            resultIcon.textContent = '🤖';
            resultTitle.textContent = 'AI Wins';
            resultTitle.style.color = 'var(--magenta)';
            resultSubtitle.textContent = 'The machine prevails. Try again!';
        } else {
            resultIcon.textContent = '🤝';
            resultTitle.textContent = 'Draw';
            resultTitle.style.color = 'var(--gold)';
            resultSubtitle.textContent = 'A well-fought game — neither side could break through.';
        }
    }
    resultOverlay.classList.add('visible');
}

function hideResult() {
    resultOverlay.classList.remove('visible');
}
