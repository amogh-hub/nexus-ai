"""
NEXUS AI v2.0 - Web Application
===================================
Complete web interface with breakthrough features.
"""

import os
import sys

from flask import Flask, render_template, request, jsonify

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.engine import NexusEngine
from utils.logger import get_logger
from utils.config_loader import get_config

logger = get_logger("webapp")
config = get_config()

app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(__file__), 'templates'),
    static_folder=os.path.join(os.path.dirname(__file__), 'static')
)
app.config['SECRET_KEY'] = 'nexus-ai-v2-local'
app.config['JSON_SORT_KEYS'] = False

engine = NexusEngine()


def initialize_engine():
    global engine
    if not engine.initialize():
        logger.error("Failed to initialize NEXUS!")
        return False
    if config.get('wikipedia.enabled', True):
        engine.start_learning()
    return True


# ==========================================
# PAGE ROUTES
# ==========================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/knowledge')
def knowledge_page():
    return render_template('knowledge.html')

@app.route('/graph')
def graph_page():
    return render_template('graph.html')

@app.route('/learning')
def learning_page():
    return render_template('learning.html')

@app.route('/awareness')
def awareness_page():
    return render_template('awareness.html')


# ==========================================
# CORE API ROUTES
# ==========================================

@app.route('/api/query', methods=['POST'])
def api_query():
    try:
        data = request.get_json()
        query = data.get('query', '').strip()
        if not query:
            return jsonify({'error': 'Empty query'}), 400
        result = engine.process_query(query)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e), 'type': 'error'}), 500

@app.route('/api/stats', methods=['GET'])
def api_stats():
    try:
        return jsonify(engine.get_stats())
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/knowledge/<concept>', methods=['GET'])
def api_knowledge(concept):
    try:
        return jsonify(engine.get_knowledge(concept))
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/search', methods=['GET'])
def api_search():
    try:
        q = request.args.get('q', '')
        limit = int(request.args.get('limit', 20))
        results = engine.knowledge_graph.search(q, limit=limit) if q else []
        return jsonify({'results': results, 'query': q})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/learn', methods=['POST'])
def api_learn():
    try:
        data = request.get_json()
        topic = data.get('topic', '')
        if not topic:
            return jsonify({'error': 'Missing topic'}), 400
        result = engine.trainer.learn_topic(topic)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/feedback', methods=['POST'])
def api_feedback():
    try:
        data = request.get_json()
        ftype = data.pop('type', 'rating')
        return jsonify(engine.submit_feedback(ftype, **data))
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/knowledge/fact', methods=['POST'])
def api_add_fact():
    """Add a single fact (second source: user/custom). Learned from: Wikipedia, User."""
    try:
        data = request.get_json() or {}
        subject = (data.get('subject') or '').strip()
        relation = (data.get('relation') or 'related_to').strip()
        obj = (data.get('object') or data.get('obj') or '').strip()
        if not subject or not obj:
            return jsonify({'error': 'subject and object required'}), 400
        source = (data.get('source') or 'User').strip() or 'User'
        if engine.knowledge_graph:
            ok = engine.knowledge_graph.add_fact(
                subject, relation, obj,
                confidence=float(data.get('confidence', 0.85)),
                source=source
            )
            return jsonify({
                'status': 'added' if ok else 'error',
                'subject': subject,
                'relation': relation,
                'object': obj,
                'source': source
            })
        return jsonify({'error': 'Knowledge graph not available'}), 503
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/knowledge/correct', methods=['POST'])
def api_correct_fact():
    """
    Fact correction UI endpoint.
    User sees a wrong fact → clicks Edit → submits correction here.
    Updates the graph edge directly.
    """
    try:
        data = request.get_json() or {}
        subject = (data.get('subject') or '').strip()
        relation = (data.get('relation') or '').strip()
        old_value = (data.get('old_value') or '').strip()
        new_value = (data.get('new_value') or '').strip()
        if not subject or not new_value:
            return jsonify({'error': 'subject and new_value required'}), 400

        if engine.knowledge_graph:
            # Add corrected fact with high user confidence, mark source
            ok = engine.knowledge_graph.add_fact(
                subject, relation or 'related_to', new_value,
                confidence=0.95,
                source='User Correction'
            )
            return jsonify({
                'status': 'corrected',
                'subject': subject,
                'relation': relation,
                'old_value': old_value,
                'new_value': new_value,
            })
        return jsonify({'error': 'Knowledge graph not available'}), 503
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/memory/sessions', methods=['GET'])
def api_memory_sessions():
    """Get recent conversation sessions."""
    try:
        limit = int(request.args.get('limit', 20))
        sessions = engine.persistent_memory.get_recent_sessions(limit)
        return jsonify({'sessions': sessions})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/memory/messages', methods=['GET'])
def api_memory_messages():
    """Get messages for a session."""
    try:
        session_id = request.args.get('session_id', '')
        limit = int(request.args.get('limit', 100))
        messages = engine.persistent_memory.get_session_messages(session_id or None, limit)
        return jsonify({'messages': messages})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/memory/search', methods=['GET'])
def api_memory_search():
    """Search past conversations."""
    try:
        q = request.args.get('q', '')
        limit = int(request.args.get('limit', 20))
        results = engine.persistent_memory.search_messages(q, limit)
        top_topics = engine.persistent_memory.get_top_topics(10)
        return jsonify({'results': results, 'top_topics': top_topics, 'query': q})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/memory/topics', methods=['GET'])
def api_memory_topics():
    """Get most frequently asked topics."""
    try:
        limit = int(request.args.get('limit', 20))
        return jsonify({'topics': engine.persistent_memory.get_top_topics(limit)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/llm/status', methods=['GET'])
def api_llm_status():
    """Get local LLM status and download info."""
    try:
        stats = engine.local_llm.get_stats()
        download_info = engine.local_llm.get_download_info()
        return jsonify({
            'loaded': stats.get('model_loaded', False),
            'model_name': stats.get('model_name', ''),
            'backend': stats.get('backend', 'none'),
            'stats': stats,
            'download_info': download_info,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ==========================================
# BREAKTHROUGH API ROUTES
# ==========================================

@app.route('/api/reliability/<topic>', methods=['GET'])
def api_reliability(topic):
    """Get reliability assessment for a topic."""
    try:
        return jsonify(engine.get_reliability(topic))
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/self-test', methods=['POST'])
def api_self_test():
    """Run self-test."""
    try:
        data = request.get_json() or {}
        num = data.get('questions', 20)
        if engine.breakthrough._initialized:
            result = engine.breakthrough.run_self_test(num)
            return jsonify(result)
        return jsonify({'error': 'Breakthrough not available'}), 503
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/self-assessment', methods=['GET'])
def api_self_assessment():
    """Get NEXUS self-assessment."""
    try:
        if engine.breakthrough._initialized:
            return jsonify({
                'assessment': engine.breakthrough.get_self_assessment(),
                'profile': engine.breakthrough.get_knowledge_profile()
            })
        return jsonify({'error': 'Not available'}), 503
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/hypotheses', methods=['GET'])
def api_hypotheses():
    """Get generated hypotheses."""
    try:
        limit = int(request.args.get('limit', 10))
        if engine.breakthrough._initialized:
            return jsonify(engine.breakthrough.generate_hypotheses(limit))
        return jsonify({'error': 'Not available'}), 503
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/calibration', methods=['GET'])
def api_calibration():
    """Get confidence calibration report."""
    try:
        if engine.breakthrough._initialized:
            return jsonify(engine.breakthrough.get_calibration_report())
        return jsonify({'error': 'Not available'}), 503
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/learning/status', methods=['GET'])
def api_learning_status():
    try:
        if engine.trainer:
            return jsonify(engine.trainer.get_learning_summary())
        return jsonify({'status': 'not_available'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/learning/history', methods=['GET'])
def api_learning_history():
    try:
        limit = int(request.args.get('limit', 50))
        if engine.trainer:
            return jsonify({'events': engine.trainer.get_recent_events(limit)})
        return jsonify({'events': []})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def api_health():
    return jsonify({
        'status': 'ok',
        'version': '2.0.0',
        'initialized': engine.is_initialized,
        'learning': engine.is_learning,
        'breakthrough': engine.breakthrough._initialized
    })


# ==========================================
# STARTUP
# ==========================================

def run_app():
    if not initialize_engine():
        print("\n❌ Failed to initialize NEXUS AI")
        return

    host = config.get('ui.host', '127.0.0.1')
    port = config.get('ui.port', 7777)

    # ====================== YOUR BEAUTIFUL BANNER ======================
    print("\n" + "=" * 55)
    print("  🧠 NEXUS AI v2.0 — The Thinking Machine")
    print(f"  📡 http://{host}:{port}")
    print("  🔬 Breakthrough features ACTIVE")
    print("  📚 Continuous learning ACTIVE")
    print("  🔒 100% local & private")
    print("=" * 55 + "\n")

    # ====================== PERMANENT CRASH FIX ======================
    # Bypass Flask CLI completely to avoid colorama + Windows error 6
    from werkzeug.serving import run_simple

    print("🚀 Starting server... (press Ctrl+C to stop)")

    try:
        run_simple(
            hostname=host,
            port=port,
            application=app,
            use_reloader=False,
            use_debugger=False,
            threaded=True
        )
    except KeyboardInterrupt:
        print("\nShutting down...")
        engine.shutdown()
    except Exception as e:
        print(f"\nServer error: {e}")

# ==========================================
# KNOWLEDGE GRAPH VISUALIZATION API
# ==========================================

@app.route('/api/graph/explore', methods=['GET'])
def api_graph_explore():
    """
    Return a subgraph around a concept for visualization.
    Returns nodes and edges in D3-compatible format.
    """
    concept = request.args.get('concept', '').strip()
    depth = min(int(request.args.get('depth', 2)), 3)
    limit = min(int(request.args.get('limit', 50)), 100)

    if not concept:
        return jsonify({'error': 'concept required'}), 400

    try:
        kg = engine.knowledge_graph
        if not kg:
            return jsonify({'error': 'Knowledge graph not available'}), 503

        nodes = {}
        edges = []
        visited = set()
        queue = [(concept, 0)]

        while queue:
            current, d = queue.pop(0)
            if current in visited or d > depth:
                continue
            visited.add(current)

            node_obj = kg.graph.find_node(current)
            if not node_obj:
                continue

            nodes[current] = {
                'id': current,
                'label': current,
                'type': node_obj.node_type,
                'confidence': node_obj.confidence,
                'depth': d,
                'size': max(10 - d * 3, 4)
            }

            if len(nodes) >= limit:
                break

            # Get outgoing edges
            out_edges = kg.graph.get_edges_from(node_obj.id)
            for edge in out_edges[:8]:
                target = edge.get('target_label', '')
                rel = edge.get('relation', '')
                conf = edge.get('confidence', 0.7)
                if target and rel:
                    edge_key = f"{current}→{target}"
                    edges.append({
                        'source': current,
                        'target': target,
                        'relation': rel,
                        'confidence': conf,
                        'label': rel.replace('_', ' ')
                    })
                    if d < depth and target not in visited:
                        queue.append((target, d + 1))

        return jsonify({
            'concept': concept,
            'nodes': list(nodes.values()),
            'edges': edges,
            'total_nodes': len(nodes),
            'total_edges': len(edges)
        })
    except Exception as e:
        logger.error(f"Graph explore error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/graph/stats', methods=['GET'])
def api_graph_stats():
    """Return high-level knowledge graph statistics."""
    try:
        kg = engine.knowledge_graph
        if not kg:
            return jsonify({'error': 'Not available'}), 503
        stats = kg.graph.get_stats()
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/graph/top-concepts', methods=['GET'])
def api_top_concepts():
    """Return top N most connected concepts."""
    limit = min(int(request.args.get('limit', 20)), 50)
    try:
        kg = engine.knowledge_graph
        if not kg:
            return jsonify([]), 503
        results = kg.graph.search_nodes('', limit=limit)
        concepts = [
            {
                'label': n.label,
                'type': n.node_type,
                'confidence': n.confidence,
                'access_count': getattr(n, 'access_count', 0)
            }
            for n in results
        ]
        return jsonify(concepts)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/infer', methods=['POST'])
def api_infer():
    """
    Multi-hop inference endpoint.
    POST {subject, relation, depth}
    Returns chain of reasoning steps.
    """
    data = request.get_json() or {}
    subject = data.get('subject', '').strip()
    relation = data.get('relation', '').strip()
    depth = min(int(data.get('depth', 3)), 5)

    if not subject:
        return jsonify({'error': 'subject required'}), 400

    try:
        reasoner = engine.multi_hop_reasoner if hasattr(engine, 'multi_hop_reasoner') else None
        logic = engine.logic_engine if hasattr(engine, 'logic_engine') else None

        if not logic:
            return jsonify({'error': 'Reasoning engine not available'}), 503

        result = logic.deduce(subject=subject, relation=relation or None)
        return jsonify({
            'subject': subject,
            'relation': relation,
            'result': result.to_dict() if hasattr(result, 'to_dict') else str(result)
        })
    except Exception as e:
        logger.error(f"Inference error: {e}")
        return jsonify({'error': str(e)}), 500
