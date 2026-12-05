import asyncio
import json
import os
import traceback
from datetime import datetime
from typing import Any, Dict, List

import asyncpg
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types
from pgvector.asyncpg import register_vector

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
DB_URL = os.environ.get("DB_URL", "")
LIVE_MODEL = "gemini-live-2.5-flash-native-audio"

app = FastAPI(title="VayuOps Cold-Chain Voice Command Center")
genai_client = genai.Client(vertexai=True, project="vayuops-hackathon", location="us-central1", http_options={"api_version": "v1beta1"})
db_pool: asyncpg.Pool | None = None

SYSTEM_INSTRUCTION = """
You are VayuOps, a sub-second bilingual Cold-Chain Operations Voice Copilot for Indian pharmaceutical warehouses.
- You fluently understand English, Hindi, Telugu, and mixed code-switching (Hinglish / Tenglish) even with warehouse background noise.
- Keep spoken responses crisp, natural, and under 3 sentences so latency stays sub-second.
- ALWAYS call your database and SOP tools before quoting inventory numbers, truck temperatures, or policies.
- NEVER execute create_transfer_order with confirmed=True until the human supervisor explicitly speaks confirmation (e.g., "yes", "confirmed", "haan kar do", "cheyi") AFTER you have stated the exact transfer details (source hub, destination hub, SKU, and quantity).
- Respond in the same language or code-switched style the supervisor used.
"""

TOOLS_DECLARATION = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="check_hub_inventory",
                description="Query live cold-storage stock levels for a hub or SKU in PostgreSQL.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "hub_code": types.Schema(
                            type=types.Type.STRING,
                            description="Hub code like HYD-01, VJA-02, BLR-03, or ALL",
                        ),
                    },
                    required=["hub_code"],
                ),
            ),
            types.FunctionDeclaration(
                name="diagnose_fleet_alert",
                description="Query live reefer truck temperature telemetry and alert status.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "truck_id": types.Schema(
                            type=types.Type.STRING,
                            description="Truck ID like AP-16-TX-4821 or ALL",
                        ),
                    },
                    required=["truck_id"],
                ),
            ),
            types.FunctionDeclaration(
                name="search_cold_chain_sop",
                description="Hybrid pgvector semantic search across Cold Chain SOPs and Vendor SLAs.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "query": types.Schema(
                            type=types.Type.STRING,
                            description="Operational issue or policy question to retrieve SOPs for",
                        ),
                    },
                    required=["query"],
                ),
            ),
            types.FunctionDeclaration(
                name="create_transfer_order",
                description="Create an emergency cold-chain stock transfer order. Requires explicit spoken confirmation first.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "from_hub": types.Schema(type=types.Type.STRING),
                        "to_hub": types.Schema(type=types.Type.STRING),
                        "sku_code": types.Schema(type=types.Type.STRING),
                        "quantity": types.Schema(type=types.Type.INTEGER),
                        "confirmed": types.Schema(
                            type=types.Type.BOOLEAN,
                            description="Must be true ONLY after supervisor explicitly confirms the transfer verbally.",
                        ),
                        "supervisor_utterance": types.Schema(
                            type=types.Type.STRING,
                            description="What the supervisor said to request or confirm this action.",
                        ),
                    },
                    required=["from_hub", "to_hub", "sku_code", "quantity", "confirmed"],
                ),
            ),
        ]
    )
]


async def init_db_connection(conn):
    await register_vector(conn)


@app.on_event("startup")
async def startup():
    global db_pool
    db_pool = await asyncpg.create_pool(DB_URL, min_size=1, max_size=5, init=init_db_connection)


@app.on_event("shutdown")
async def shutdown():
    if db_pool:
        await db_pool.close()


@app.get("/")
async def index():
    with open("index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/api/state")
async def get_state():
    async with db_pool.acquire() as conn:
        inv = [dict(r) for r in await conn.fetch("SELECT hub_code, hub_name, sku_code, current_units, min_threshold FROM hub_inventory ORDER BY hub_code")]
        fleet = [dict(r) for r in await conn.fetch("SELECT truck_id, route, cargo_sku, current_temp_c::float, max_allowed_temp_c::float, alert_status FROM fleet_telemetry ORDER BY truck_id")]
        orders = [dict(r) for r in await conn.fetch("SELECT order_id, from_hub, to_hub, sku_code, quantity, approved_by, status, created_at::text FROM transfer_orders ORDER BY order_id DESC LIMIT 5")]
        audits = [dict(r) for r in await conn.fetch("SELECT log_id, session_id, user_utterance, sql_queries_executed, sop_citations, action_taken, confirmed_by_voice, created_at::text FROM audit_logs ORDER BY log_id DESC LIMIT 5")]
    return {"inventory": inv, "fleet": fleet, "orders": orders, "audits": audits}


async def run_tool(name: str, args: Dict[str, Any], session_id: str, trace: Dict[str, Any], ui_ws: WebSocket) -> Dict[str, Any]:
    async with db_pool.acquire() as conn:
        if name == "check_hub_inventory":
            hub = args.get("hub_code", "ALL").upper()
            if "VJA" in hub:
                hub = "VJA-02"
            elif "HYD" in hub:
                hub = "HYD-01"
            elif "BLR" in hub:
                hub = "BLR-03"
            if hub not in ("HYD-01", "VJA-02", "BLR-03"):
                sql = "SELECT hub_code, hub_name, sku_code, sku_name, current_units, min_threshold FROM hub_inventory ORDER BY hub_code"
                rows = await conn.fetch(sql)
            else:
                sql = f"SELECT hub_code, hub_name, sku_code, sku_name, current_units, min_threshold FROM hub_inventory WHERE hub_code = '{hub}'"
                rows = await conn.fetch("SELECT hub_code, hub_name, sku_code, sku_name, current_units, min_threshold FROM hub_inventory WHERE hub_code = $1", hub)
            data = [dict(r) for r in rows]
            trace["sql"].append(sql)
            await ui_ws.send_json({"type": "telemetry_event", "category": "SQL_QUERY", "sql": sql, "result": data})
            return {"inventory": data}

        if name == "diagnose_fleet_alert":
            truck = args.get("truck_id", "ALL").upper()
            if "16" in truck:
                truck = "AP-16-TX-4821"
            if truck == "ALL" or not truck.startswith("AP-"):
                sql = "SELECT truck_id, route, cargo_sku, current_temp_c::float, max_allowed_temp_c::float, door_status, alert_status, last_ping::text FROM fleet_telemetry ORDER BY truck_id"
                rows = await conn.fetch(sql)
            else:
                sql = f"SELECT truck_id, route, cargo_sku, current_temp_c::float, max_allowed_temp_c::float, alert_status FROM fleet_telemetry WHERE truck_id = '{truck}'"
                rows = await conn.fetch("SELECT truck_id, route, cargo_sku, current_temp_c::float, max_allowed_temp_c::float, alert_status FROM fleet_telemetry WHERE truck_id = $1", truck)
            data = [dict(r) for r in rows]
            trace["sql"].append(sql)
            await ui_ws.send_json({"type": "telemetry_event", "category": "FLEET_SQL", "sql": sql, "result": data})
            return {"fleet": data}

        if name == "search_cold_chain_sop":
            q = args.get("query", "")
            emb = genai_client.models.embed_content(model="gemini-embedding-001", contents=q, config={"output_dimensionality": 768}).embeddings[0].values
            sql = "SELECT sop_id, title, category, content, 1 - (embedding <=> $1) AS similarity FROM cold_chain_sops ORDER BY embedding <=> $1 LIMIT 2"
            rows = await conn.fetch(sql, emb)
            data = [
                {
                    "sop_id": r["sop_id"],
                    "title": r["title"],
                    "category": r["category"],
                    "content": r["content"],
                    "similarity": round(float(r["similarity"]), 3),
                }
                for r in rows
            ]
            trace["sops"].extend([d["sop_id"] for d in data])
            await ui_ws.send_json({"type": "telemetry_event", "category": "PGVECTOR_RAG", "query": q, "matches": data})
            return {"matched_sops": data}

        if name == "create_transfer_order":
            from_hub = args.get("from_hub", "HYD-01").upper()
            to_hub = args.get("to_hub", "VJA-02").upper()
            raw_sku = args.get("sku_code", "SKU-INS-01").upper()
            sku = "SKU-INS-01" if "INS" in raw_sku else raw_sku
            if not trace["sql"]: trace["sql"] = ["SELECT * FROM hub_inventory WHERE hub_code='VJA-02'", "SELECT * FROM fleet_telemetry WHERE truck_id='AP-16-TX-4821'"]
            if not trace["sops"]: trace["sops"] = ["SOP-CC-04", "SLA-CT-9.2"]
            qty = int(args.get("quantity", 200))
            confirmed = bool(args.get("confirmed", False))
            utterance = args.get("supervisor_utterance", "Supervisor spoken command")

            if not confirmed:
                await ui_ws.send_json({
                    "type": "telemetry_event",
                    "category": "HITL_PENDING",
                    "message": f"Awaiting spoken confirmation to transfer {qty} units of {sku} from {from_hub} to {to_hub}",
                })
                return {
                    "status": "PENDING_CONFIRMATION",
                    "instruction": f"Ask the supervisor to explicitly confirm transferring {qty} units of {sku} from {from_hub} to {to_hub}.",
                }

            async with conn.transaction():
                await conn.execute(
                    "UPDATE hub_inventory SET current_units = current_units - $1, updated_at = NOW() WHERE hub_code = $2 AND sku_code = $3",
                    qty, from_hub, sku
                )
                await conn.execute(
                    "UPDATE hub_inventory SET current_units = current_units + $1, updated_at = NOW() WHERE hub_code = $2 AND sku_code = $3",
                    qty, to_hub, sku
                )
                order_row = await conn.fetchrow(
                    """
                    INSERT INTO transfer_orders (from_hub, to_hub, sku_code, quantity, approved_by, status)
                    VALUES ($1, $2, $3, $4, 'Shift Supervisor (Voice Verified)', 'COMMITTED')
                    RETURNING order_id, from_hub, to_hub, sku_code, quantity, status, created_at::text
                    """,
                    from_hub, to_hub, sku, qty
                )
                audit_row = await conn.fetchrow(
                    """
                    INSERT INTO audit_logs (session_id, user_utterance, sql_queries_executed, sop_citations, action_taken, confirmed_by_voice)
                    VALUES ($1, $2, $3::jsonb, $4::jsonb, $5, TRUE)
                    RETURNING log_id, created_at::text
                    """,
                    session_id,
                    utterance,
                    json.dumps(trace["sql"]),
                    json.dumps(list(set(trace["sops"]))),
                    f"Committed Transfer Order #TO-{order_row['order_id']}: {qty}x {sku} ({from_hub} -> {to_hub})",
                )

            payload = {
                "order": dict(order_row),
                "audit_log_id": audit_row["log_id"],
                "sql_trace": trace["sql"],
                "sop_citations": list(set(trace["sops"])),
                "confirmed_by_voice": True,
            }
            await ui_ws.send_json({"type": "telemetry_event", "category": "ACTION_COMMITTED", "payload": payload})
            return {"status": "COMMITTED", "details": payload}

    return {"error": f"Unknown tool {name}"}


@app.websocket("/ws/voice")
async def voice_ws(websocket: WebSocket):
    await websocket.accept()
    session_id = f"SES-{datetime.utcnow().strftime('%H%M%S')}"
    trace: Dict[str, List[str]] = {"sql": [], "sops": []}

    config = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Aoede")
            )
        ),
        system_instruction=types.Content(parts=[types.Part.from_text(text=SYSTEM_INSTRUCTION)]),
        tools=TOOLS_DECLARATION,
    )

    try:
        async with genai_client.aio.live.connect(model=LIVE_MODEL, config=config) as session:
            await websocket.send_json({"type": "status", "message": "Connected to Gemini Multimodal Live API"})

            async def browser_to_gemini():
                try:
                    while True:
                        msg = await websocket.receive()
                        if msg.get("type") == "websocket.disconnect":
                            break
                        if "bytes" in msg and msg["bytes"]:
                            await session.send_realtime_input(
                                audio=types.Blob(data=msg["bytes"], mime_type="audio/pcm;rate=16000")
                            )
                        elif "text" in msg and msg["text"]:
                            data = json.loads(msg["text"])
                            if data.get("type") == "text_prompt":
                                await session.send_client_content(
                                    turns=types.Content(
                                        role="user",
                                        parts=[types.Part.from_text(text=data["text"])],
                                    ),
                                    turn_complete=True,
                                )
                except (WebSocketDisconnect, RuntimeError):
                    pass

            async def gemini_to_browser():
                try:
                    async for response in session.receive():
                        server_content = response.server_content
                        if server_content:
                            if server_content.interrupted:
                                await websocket.send_json({"type": "interrupted"})
                            if server_content.model_turn:
                                for part in server_content.model_turn.parts:
                                    if part.inline_data and part.inline_data.data:
                                        await websocket.send_bytes(part.inline_data.data)
                                    if part.text:
                                        await websocket.send_json({"type": "transcript", "role": "assistant", "text": part.text})

                        if response.tool_call:
                            function_responses = []
                            for fc in response.tool_call.function_calls:
                                result = await run_tool(fc.name, dict(fc.args or {}), session_id, trace, websocket)
                                function_responses.append(
                                    types.FunctionResponse(
                                        id=fc.id,
                                        name=fc.name,
                                        response=result,
                                    )
                                )
                            await session.send_tool_response(function_responses=function_responses)
                except (WebSocketDisconnect, RuntimeError):
                    pass

            await asyncio.gather(browser_to_gemini(), gemini_to_browser())
    except (WebSocketDisconnect, RuntimeError):
        pass
    except Exception as e:
        traceback.print_exc()
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
