import { useEffect, useRef, useState } from "react";
import {
  Stage, Layer, Image as KonvaImage, Rect, Transformer,
  Text as KonvaText,
} from "react-konva";
const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const COLORS = { car: "#22c55e", truck: "#f97316", pedestrian: "#3b82f6" };
const DEFAULT_LABELS = ["car", "truck", "pedestrian"];
const CUSTOM_LABELS_STORAGE_KEY = "annotation_custom_labels_v1";
const isValidClassName = (name) => /^[a-z][a-z0-9_-]{0,49}$/.test(name);

function loadCustomLabels() {
  try {
    const stored = JSON.parse(window.localStorage.getItem(CUSTOM_LABELS_STORAGE_KEY) || "[]");
    if (!Array.isArray(stored)) return [];
    return [...new Set(stored.filter((name) =>
      typeof name === "string" && isValidClassName(name) && !DEFAULT_LABELS.includes(name)
    ))];
  } catch {
    return [];
  }
}

const MIN_BOX_SIZE = 5;
const clamp = (value, min, max) => Math.max(min, Math.min(value, max));
const formatTime = (ms) => {
  const seconds = Math.floor(ms / 1000);
  return `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
};

function annotationToBox(item, scale) {
  return {
    id: String(item.annotation_id),
    label: item.label,
    source: item.source ?? "manual",
    confidence: item.confidence ?? null,
    x: item.bbox.x_min * scale,
    y: item.bbox.y_min * scale,
    width: (item.bbox.x_max - item.bbox.x_min) * scale,
    height: (item.bbox.y_max - item.bbox.y_min) * scale,
  };
}

export default function AnnotationCanvas({ imageUrl, imageId, projectLabels = null, projectId = null }) {
  const [image, setImage] = useState(null);
  const [boxes, setBoxes] = useState([]);
  const [aiSuggestions, setAiSuggestions] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [selectedSuggestionId, setSelectedSuggestionId] = useState(null);
  const [label, setLabel] = useState("car");

  const [customLabels, setCustomLabels] = useState(loadCustomLabels);
  const availableLabels = projectLabels ?? [...DEFAULT_LABELS, ...customLabels];
  useEffect(() => {
  if (projectLabels !== null) {
    setLabel(projectLabels[0] ?? "");
  }
}, [projectLabels]);
  const [newClassName, setNewClassName] = useState("");

  const [drawing, setDrawing] = useState(null);
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.25);
  const [loading, setLoading] = useState(false);
  const [predicting, setPredicting] = useState(false);
  const [message, setMessage] = useState("");

  const [studyMode, setStudyMode] = useState("manual");
  const [session, setSession] = useState(null);
  const [paused, setPaused] = useState(false);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [inferenceMs, setInferenceMs] = useState(0);
  const [sessionBusy, setSessionBusy] = useState(false);
  const [eventError, setEventError] = useState("");

  const transformerRef = useRef(null);
  const shapeRefs = useRef({});
  const clockRef = useRef({ accrued: 0, since: null });
  const eventsQueueRef = useRef(Promise.resolve());
  const eventFailedRef = useRef(false);
  const sessionRef = useRef(null);
  const sessionBusyRef = useRef(false);
  const inferenceTotalRef = useRef(0);

  // Keep the class vocabulary available after a browser refresh.
  useEffect(() => {
    try {
      window.localStorage.setItem(CUSTOM_LABELS_STORAGE_KEY, JSON.stringify(customLabels));
    } catch {
      // Annotation storage still works if browser storage is disabled.
    }
  }, [customLabels]);

  function includeSavedLabels(annotations) {
    const discovered = annotations
      .map((item) => item.label)
      .filter((name) => typeof name === "string" && isValidClassName(name) && !DEFAULT_LABELS.includes(name));
    if (discovered.length) {
      setCustomLabels((previous) => [...new Set([...previous, ...discovered])]);
    }
  }

  const width = image ? Math.min(900, image.width) : 0;
  const scale = image ? width / image.width : 1;
  const height = image ? image.height * scale : 0;
  const selectedSuggestion = aiSuggestions.find((s) => s.id === selectedSuggestionId);
  const visibleSuggestions = aiSuggestions.filter((s) => s.confidence >= confidenceThreshold);

  function clockValue() {
    const c = clockRef.current;
    return c.accrued + (c.since === null ? 0 : performance.now() - c.since);
  }
  function pauseClock() {
    const c = clockRef.current;
    if (c.since !== null) {
      c.accrued += performance.now() - c.since;
      c.since = null;
    }
    setElapsedMs(c.accrued);
  }
  function resumeClock() {
    if (clockRef.current.since === null) clockRef.current.since = performance.now();
  }
  function canEdit() {
    if (sessionBusyRef.current) return false;
    if (sessionRef.current && paused) {
      setMessage("Resume the session before annotating.");
      return false;
    }
    return true;
  }
  useEffect(() => {
    const timer = setInterval(() => setElapsedMs(clockValue()), 250);
    return () => clearInterval(timer);
  }, []);

  // A study session is explicitly started; actions outside a session still work
  // but must never be reported as study measurements.
  async function startSession() {
    if (!image || !imageId || session || sessionBusyRef.current) return;
    if (boxes.length > 0 || aiSuggestions.length > 0) {
      setMessage("For a controlled study, upload a fresh image with no existing labels or suggestions.");
      return;
    }
    sessionBusyRef.current = true;
    setSessionBusy(true);
    try {
      const response = await fetch(`${API_URL}/sessions/start`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_id: imageId, mode: studyMode }),
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      sessionRef.current = data;
      setSession(data);
      clockRef.current = { accrued: 0, since: performance.now() };
      inferenceTotalRef.current = 0;
      eventsQueueRef.current = Promise.resolve();
      eventFailedRef.current = false;
      setEventError("");
      setElapsedMs(0);
      setInferenceMs(0);
      setPaused(false);
      setMessage(`Study session started (${data.mode}).`);
    } catch (error) {
      setMessage(`Session start failed: ${error.message}`);
    } finally {
      sessionBusyRef.current = false;
      setSessionBusy(false);
    }
  }

  function togglePause() {
    if (!session || sessionBusyRef.current || predicting) return;
    if (paused) resumeClock();
    else pauseClock();
    setPaused((old) => !old);
  }

  function recordEvent(eventType, annotationId, details = {}) {
    const current = sessionRef.current;
    if (!current) return;
    const payload = {
      event_type: eventType,
      annotation_id: annotationId ? String(annotationId) : null,
      details,
    };
    eventsQueueRef.current = eventsQueueRef.current.then(async () => {
      const response = await fetch(`${API_URL}/sessions/${current.session_id}/events`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!response.ok) throw new Error(`${eventType}: HTTP ${response.status}`);
    }).catch((error) => {
      eventFailedRef.current = true;
      setEventError(`Event logging failed (${error.message}). Do not use this session for evaluation.`);
    });
  }

  async function finishSession() {
    if (!session || sessionBusyRef.current || predicting) return;
    sessionBusyRef.current = true;
    setSessionBusy(true);
    const wasRunning = clockRef.current.since !== null;
    pauseClock();
    try {
      await eventsQueueRef.current;
      if (eventFailedRef.current) throw new Error("Some events were not saved; session cannot be considered valid.");
      // Saving final boxes is mandatory before marking an experiment complete.
      await persistAnnotations();
      const duration = Math.round(clockValue());
      const response = await fetch(`${API_URL}/sessions/${session.session_id}/finish`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          active_duration_ms: duration,
          inference_ms: Number(inferenceTotalRef.current.toFixed(2)),
        }),
      });
      if (!response.ok) throw new Error(`Finish HTTP ${response.status}`);
      const data = await response.json();
      sessionRef.current = null;
      setSession(null);
      setBoxes((all) => all.filter((box) => box.source !== "ai"));
setSelectedId(null);
      setPaused(false);
      setMessage(`Session completed. Human session time: ${formatTime(duration)}. ID: ${data.session_id}`);
    } catch (error) {
      if (wasRunning) resumeClock();
      setMessage(`Finish failed: ${error.message}`);
    } finally {
      sessionBusyRef.current = false;
      setSessionBusy(false);
    }
  }

  useEffect(() => {
    let cancelled = false;
    const img = new window.Image();
    setImage(null); setBoxes([]); setAiSuggestions([]);
    setSelectedId(null); setSelectedSuggestionId(null); setDrawing(null);
    setMessage(""); shapeRefs.current = {};
    img.onload = () => { if (!cancelled) setImage(img); };
    img.onerror = () => { if (!cancelled) setMessage("Could not load image."); };
    if (imageUrl) img.src = imageUrl;
    return () => { cancelled = true; };
  }, [imageUrl]);

  useEffect(() => {
    if (!image || !imageId) return;
    let cancelled = false;
    async function restore() {
      try {
        const response = await fetch(`${API_URL}/images/${imageId}/annotations`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();
        const imageScale = Math.min(900, image.width) / image.width;
        if (!cancelled) {
          includeSavedLabels(data.annotations);
          setBoxes(data.annotations.map((a) => annotationToBox(a, imageScale)));
          setSelectedId(null);
        }
      } catch (error) {
        if (!cancelled) setMessage(`Restore failed: ${error.message}`);
      }
    }
    restore();
    return () => { cancelled = true; };
  }, [image, imageId]);

  useEffect(() => {
    const transformer = transformerRef.current;
    if (!transformer) return;
    const node = shapeRefs.current[selectedId];
    transformer.nodes(node ? [node] : []);
    transformer.getLayer()?.batchDraw();
  }, [selectedId, boxes]);

  function selectBox(box) {
    setSelectedId(box.id); setSelectedSuggestionId(null); setLabel(box.label);
  }
  function selectSuggestion(s) {
    setSelectedSuggestionId(s.id); setSelectedId(null); setLabel(s.label);
  }
  function removeSuggestion(id) {
    setAiSuggestions((all) => all.filter((s) => s.id !== id));
    setSelectedSuggestionId(null);
  }
  async function generateAiSuggestions() {
    if (!image || !imageId || predicting || loading || sessionBusyRef.current) return;
    if (session && session.mode === "manual") {
      setMessage("AI suggestions are disabled during manual-only study sessions.");
      return;
    }
    if (session && paused) {
      setMessage("Resume the session before generating suggestions.");
      return;
    }
    if (aiSuggestions.length > 0 && !window.confirm("Replace pending suggestions?")) return;
    setPredicting(true);
    setMessage("Generating AI suggestions...");
    const shouldResume = Boolean(session && clockRef.current.since !== null);
    if (shouldResume) pauseClock();
    try {
      const endpoint = projectId
  ? `${API_URL}/projects/${projectId}/images/${imageId}/predict?conf=0.01`
  : `${API_URL}/images/${imageId}/predict?conf=0.01`;

const response = await fetch(endpoint, { method: "POST" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      setAiSuggestions(data.predictions.map((p) => ({
        id: p.prediction_id, label: p.label, confidence: p.confidence,
        x: p.bbox.x_min * scale, y: p.bbox.y_min * scale,
        width: (p.bbox.x_max - p.bbox.x_min) * scale,
        height: (p.bbox.y_max - p.bbox.y_min) * scale,
      })));
      setSelectedSuggestionId(null); setSelectedId(null);
      if (session) {
        inferenceTotalRef.current += data.inference_ms;
        setInferenceMs(inferenceTotalRef.current);
      }
      setMessage(`Generated ${data.predictions.length} AI suggestions.`);
    } catch (error) {
      setMessage(`Prediction failed: ${error.message}`);
    } finally {
      if (shouldResume) resumeClock();
      setPredicting(false);
    }
  }

  function acceptSuggestion() {
    if (!selectedSuggestion || !canEdit()) return;
    const box = { ...selectedSuggestion, source: "ai_accepted" };
    setBoxes((all) => [...all, box]);
    removeSuggestion(box.id); setSelectedId(box.id);
    recordEvent("ai_accept", box.id, { label: box.label, confidence: box.confidence });
    setMessage("AI suggestion accepted. Save annotations to persist.");
  }
  

function editSuggestion() {
  if (!selectedSuggestion || !canEdit()) return;

  // "ai" is temporary until the user actually modifies the box.
  const box = {
    ...selectedSuggestion,
    source: "ai",
  };

  setBoxes((all) => [...all, box]);
  removeSuggestion(box.id);
  setSelectedId(box.id);
  setLabel(box.label);

  setMessage(
    "Edit the box by moving, resizing, or changing its class. Unchanged edit previews are not saved."
  );
}

  function rejectSuggestion() {
    if (!selectedSuggestion || !canEdit()) return;
    recordEvent("ai_reject", selectedSuggestion.id, {
      label: selectedSuggestion.label, confidence: selectedSuggestion.confidence,
    });
    removeSuggestion(selectedSuggestion.id);
    setMessage("Suggestion rejected; it will not become a final annotation.");
  }

  function updateBox(id, changes) {
    if (!canEdit()) return;
    const before = boxes.find((b) => b.id === id);
    if (!before) return;
    const changed = Object.entries(changes).some(([key, value]) =>
      typeof value === "number" ? Math.abs(value - before[key]) > 0.5 : before[key] !== value
    );
    if (!changed) return;
    setBoxes((all) => all.map((b) => b.id === id ? {
      ...b, ...changes,
      source: b.source === "ai_accepted" || b.source === "ai_edited" || b.source === "ai"
        ? "ai_edited" : "manual",
    } : b));
    if (before.source === "ai_accepted" || before.source === "ai_edited" || before.source === "ai") {
      recordEvent("ai_edit", id, { changes });
    }
  }

function addCustomClass() {
  const name = newClassName.trim().toLowerCase().replace(/\s+/g, "_");

  if (!isValidClassName(name)) {
    setMessage("Class name must start with a letter and contain only letters, numbers, _ or - (max 50 characters).");
    return;
  }

  const existing = [...DEFAULT_LABELS, ...customLabels];

  if (existing.includes(name)) {
    setMessage("This class already exists.");
    setLabel(name);
    return;
  }

  setCustomLabels((previous) => [...previous, name]);
  setLabel(name);
  setNewClassName("");
  setSelectedId(null);
  setSelectedSuggestionId(null);
  setMessage(`Custom class "${name}" added. Draw a box to annotate it.`);
}

  function changeLabel(next) {
    setLabel(next);
    if (selectedId !== null) {
      updateBox(selectedId, { label: next });
      setMessage("Label changed. Save to persist.");
    }
  }
  function deleteSelected() {
    if (selectedId === null || !canEdit()) return;
    recordEvent("delete", selectedId);
    setBoxes((all) => all.filter((b) => b.id !== selectedId));
    setSelectedId(null);
    setMessage("Final annotation deleted. Save to persist.");
  }
  function startDrawing(event) {
    if (!canEdit() || event.target !== event.target.getStage()) return;
    const p = event.target.getStage().getPointerPosition();
    if (!p || p.x < 0 || p.y < 0 || p.x > width || p.y > height) return;
    setSelectedId(null); setSelectedSuggestionId(null);
    setDrawing({ x: p.x, y: p.y, width: 0, height: 0 });
  }
  function updateDrawing(event) {
    if (!drawing) return;
    const p = event.target.getStage().getPointerPosition();
    if (!p) return;
    const x = clamp(p.x, 0, width), y = clamp(p.y, 0, height);
    setDrawing((curr) => curr ? { ...curr, width: x - curr.x, height: y - curr.y } : null);
  }
  function finishDrawing() {
    if (!drawing) return;
    const x = Math.min(drawing.x, drawing.x + drawing.width);
    const y = Math.min(drawing.y, drawing.y + drawing.height);
    const boxWidth = Math.abs(drawing.width), boxHeight = Math.abs(drawing.height);
    if (boxWidth >= MIN_BOX_SIZE && boxHeight >= MIN_BOX_SIZE && canEdit()) {
      const id = crypto.randomUUID();
      setBoxes((all) => [...all, {
        id, x, y, width: boxWidth, height: boxHeight,
        label, source: "manual", confidence: null,
      }]);
      recordEvent("manual_add", id, { label });
      setMessage("Manual box created. Save to persist.");
    }
    setDrawing(null);
  }

  function serializeBox(box) {
    const xMin = clamp(box.x / scale, 0, image.width);
    const yMin = clamp(box.y / scale, 0, image.height);
    const xMax = clamp((box.x + box.width) / scale, 0, image.width);
    const yMax = clamp((box.y + box.height) / scale, 0, image.height);
    if (xMax <= xMin || yMax <= yMin) throw new Error("Invalid bounding box dimensions.");
    return {
      annotation_id: String(box.id), image_id: imageId,
      label: box.label, source: box.source ?? "manual", confidence: box.confidence ?? null,
      bbox: { x_min: xMin, y_min: yMin, x_max: xMax, y_max: yMax },
    };
  }
  async function persistAnnotations() {
    const response = await fetch(`${API_URL}/images/${imageId}/annotations`, {
      method: "PUT", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(
  boxes.filter((box) => box.source !== "ai").map(serializeBox)
),
    });
    if (!response.ok) {
      const payload = await response.text();
      throw new Error(`Save HTTP ${response.status}: ${payload.slice(0, 300)}`);
    }
    return response.json();
  }
  async function saveAnnotations() {
    if (!image || !imageId || loading || sessionBusyRef.current) return;
    setLoading(true);
    try {
      const result = await persistAnnotations();
      setMessage(`Saved ${result.saved_count} final annotations.`);
    } catch (error) {
      setMessage(`Save failed: ${error.message}`);
    } finally {
      setLoading(false);
    }
  }
  async function reloadAnnotations() {
    if (!image || !imageId || loading || sessionBusyRef.current) return;
    if (session && !window.confirm("Reload will overwrite unsaved work in this study session. Continue?")) return;
    setLoading(true);
    try {
      const response = await fetch(`${API_URL}/images/${imageId}/annotations`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      includeSavedLabels(data.annotations);
      setBoxes(data.annotations.map((a) => annotationToBox(a, scale)));
      setSelectedId(null);
      setMessage(`Loaded ${data.annotations.length} final annotations.`);
    } catch (error) {
      setMessage(`Reload failed: ${error.message}`);
    } finally {
      setLoading(false);
    }
  }

  if (!image) return <p>{message || "Loading annotation image..."}</p>;
  return (
    <div className="annotation-editor-layout">
      <section className="studio-ai-toolbar" aria-label="Annotation editor tools">
        <div className="studio-toolbar-row">
          <div className="studio-session">
            <span className="studio-toolbar-caption">Mode</span>
            <select id="study-mode" aria-label="Study mode" value={studyMode}
              disabled={Boolean(session) || sessionBusy}
              onChange={(e) => setStudyMode(e.target.value)}>
              <option value="manual">Manual only</option>
              <option value="ai_assisted">AI-assisted</option>
            </select>
            {!session ? (
              <button onClick={startSession} disabled={sessionBusy}>Start Session</button>
            ) : (
              <>
                <button onClick={togglePause} disabled={sessionBusy || predicting}>{paused ? "Resume" : "Pause"}</button>
                <button onClick={finishSession} disabled={sessionBusy || predicting}>{sessionBusy ? "Finishing..." : "Finish Session"}</button>
              </>
            )}
            <span className="studio-timer">Timer: {formatTime(elapsedMs)}{session ? (paused ? " (paused)" : " (running)") : ""}</span>
            <span className="studio-timer">YOLO: {(inferenceMs / 1000).toFixed(2)} s</span>
          </div>
          <div className="studio-persist">
            <button onClick={reloadAnnotations} disabled={loading || sessionBusy}>Reload</button>
            <button onClick={saveAnnotations} disabled={loading || sessionBusy} className="studio-save-button">Save Annotations</button>
          </div>
        </div>
        <div className="studio-toolbar-row studio-tools-second-row">
          <div className="studio-toolset">
            <label htmlFor="annotation-label">Draw class</label>
            <select id="annotation-label" value={label} onChange={(e) => changeLabel(e.target.value)}>
              {availableLabels.map((className) => <option key={className} value={className}>{className}</option>)}
            </select>
            <label htmlFor="selected-annotation">Selected box</label>
            <select id="selected-annotation" value={selectedId ?? ""}
              onChange={(event) => {
                const selectedBox = boxes.find((box) => String(box.id) === event.target.value);
                if (selectedBox) selectBox(selectedBox);
                else setSelectedId(null);
              }}>
              <option value="">None</option>
              {boxes.map((box, index) => <option key={box.id} value={String(box.id)}>{index + 1}. {box.label}</option>)}
            </select>
            <button onClick={deleteSelected} disabled={selectedId === null}>Delete Box</button>
          </div>
          <div className="studio-toolset">
            <button onClick={generateAiSuggestions}
              disabled={predicting || loading || (session && session.mode === "manual") || sessionBusy}
              className="studio-generate-button">
              {predicting ? "Generating..." : "Generate AI Suggestions"}
            </button>
            <label htmlFor="confidence-slider">Confidence: <strong>{confidenceThreshold.toFixed(2)}</strong></label>
            <input id="confidence-slider" type="range" min="0.01" max="1" step="0.01"
              value={confidenceThreshold} onChange={(e) => {
                setConfidenceThreshold(Number(e.target.value)); setSelectedSuggestionId(null);
              }}/>
          </div>
        </div>
        <div className="studio-toolbar-foot">
          <span><strong>{boxes.length}</strong> final · <strong>{aiSuggestions.length}</strong> pending · <strong>{visibleSuggestions.length}</strong> visible AI</span>
          <span>Yellow dashed = pending AI · Solid = final</span>
          {session && <span>Session: {session.session_id}</span>}
          {eventError && <span role="alert" className="error">{eventError}</span>}
          {message && <span role="status">{message}</span>}
        </div>
      </section>
      <div className="annotation-stage">
        <Stage width={width} height={height} onMouseDown={startDrawing}
          onMouseMove={updateDrawing} onMouseUp={finishDrawing}>
          <Layer><KonvaImage image={image} width={width} height={height} listening={false}/></Layer>
          <Layer>
            {visibleSuggestions.map((s) => <Rect key={`pending-${s.id}`} x={s.x} y={s.y}
              width={s.width} height={s.height} dash={[8, 5]}
              stroke={selectedSuggestionId === s.id ? "#f97316" : "#eab308"}
              strokeWidth={selectedSuggestionId === s.id ? 3 : 2}
              onClick={() => selectSuggestion(s)} onTap={() => selectSuggestion(s)}/>)}
            {selectedSuggestion && selectedSuggestion.confidence >= confidenceThreshold &&
              <KonvaText x={selectedSuggestion.x} y={Math.max(0, selectedSuggestion.y - 19)}
                text={`${selectedSuggestion.label} ${selectedSuggestion.confidence.toFixed(2)}`}
                fontSize={15} fill="#eab308" listening={false}/>}
          </Layer>
          <Layer>
            {boxes.map((box) => <Rect key={box.id}
              ref={(node) => { if (node) shapeRefs.current[box.id] = node; else delete shapeRefs.current[box.id]; }}
              x={box.x} y={box.y} width={box.width} height={box.height}
              
stroke={COLORS[box.label] ?? "#a855f7"}
strokeWidth={2}
fill="rgba(0,0,0,0.001)"
draggable

              dragBoundFunc={(pos) => ({
                x: clamp(pos.x, 0, Math.max(0, width - box.width)),
                y: clamp(pos.y, 0, Math.max(0, height - box.height)),
              })}
              onClick={() => selectBox(box)} onTap={() => selectBox(box)}
              onDragEnd={(e) => updateBox(box.id, { x: e.target.x(), y: e.target.y() })}
              onTransformEnd={(e) => {
                const node = e.target;
                const rawWidth = node.width() * node.scaleX(), rawHeight = node.height() * node.scaleY();
                node.scaleX(1); node.scaleY(1);
                const x = clamp(node.x(), 0, width - MIN_BOX_SIZE);
                const y = clamp(node.y(), 0, height - MIN_BOX_SIZE);
                const newWidth = clamp(rawWidth, MIN_BOX_SIZE, width - x);
                const newHeight = clamp(rawHeight, MIN_BOX_SIZE, height - y);
                node.x(x); node.y(y); node.width(newWidth); node.height(newHeight);
                updateBox(box.id, { x, y, width: newWidth, height: newHeight });
              }}/>) }
            {drawing && <Rect x={Math.min(drawing.x, drawing.x + drawing.width)}
              y={Math.min(drawing.y, drawing.y + drawing.height)}
              width={Math.abs(drawing.width)} height={Math.abs(drawing.height)}
              stroke={COLORS[label] ?? "#a855f7"} strokeWidth={2} dash={[6, 4]} listening={false}/>}
            <Transformer ref={transformerRef} rotateEnabled={false} flipEnabled={false}
              boundBoxFunc={(oldBox, next) => {
                const valid = next.width >= MIN_BOX_SIZE && next.height >= MIN_BOX_SIZE &&
                  next.x >= 0 && next.y >= 0 && next.x + next.width <= width &&
                  next.y + next.height <= height;
                return valid ? next : oldBox;
              }}/>
          </Layer>
        </Stage>
      </div>
      <aside className="studio-annotations-panel" aria-label="AI assistance and annotation layers">
        <div className="studio-panel-header">
          <strong>AI Assistance & Annotations</strong>
          <span>{boxes.length} final · {visibleSuggestions.length} AI visible</span>
        </div>
        {selectedSuggestion && selectedSuggestion.confidence >= confidenceThreshold && (
          <div className="studio-review-card">
            <div className="studio-review-info">
              <strong>Selected AI suggestion</strong>
              <span>{selectedSuggestion.label} · {(selectedSuggestion.confidence * 100).toFixed(1)}%</span>
            </div>
            <div className="studio-review-buttons">
              <button onClick={acceptSuggestion} className="studio-accept-button">Accept</button>
              <button onClick={editSuggestion}>Edit</button>
              <button onClick={rejectSuggestion} className="studio-reject-button">Reject</button>
            </div>
          </div>
        )}
        <div className="studio-layer-heading">Annotation layers</div>
        <div className="studio-annotation-rows">
          {boxes.map((box, index) => (
            <button key={`final-row-${box.id}`} type="button"
              className={`studio-layer-row ${String(selectedId) === String(box.id) ? "is-selected" : ""}`}
              onClick={() => selectBox(box)}>
              <span className="studio-row-index">{index + 1}.</span>
              <span className="studio-row-name">{box.label}</span>
              <span className="studio-status-final">Final</span>
            </button>
          ))}
          {visibleSuggestions.map((suggestion, index) => (
            <button key={`pending-row-${suggestion.id}`} type="button"
              className={`studio-layer-row ${selectedSuggestionId === suggestion.id ? "is-selected" : ""}`}
              onClick={() => selectSuggestion(suggestion)}>
              <span className="studio-row-index">{boxes.length + index + 1}.</span>
              <span className="studio-row-name">{suggestion.label}</span>
              <span className="studio-status-pending">AI {(suggestion.confidence * 100).toFixed(0)}%</span>
              <span className="studio-row-review">Review</span>
            </button>
          ))}
          {boxes.length === 0 && visibleSuggestions.length === 0 && (
            <p className="studio-empty-layers">No annotations yet. Draw a box or generate AI suggestions.</p>
          )}
        </div>
        <p className="studio-panel-hint">Click any AI row to select it, then use Accept, Edit or Reject above. The existing real YOLO model and review logic remain unchanged.</p>
      </aside>
    </div>
  );
}
  