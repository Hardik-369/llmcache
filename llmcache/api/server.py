import os
from flask import Flask, request, jsonify, render_template
from ..core.wrapper import CachedLLM

app = Flask(__name__, template_folder="templates", static_folder="static")

# State management for the LLM instance
_llm_instance = None

def get_llm():
    global _llm_instance
    if _llm_instance is None:
        provider = os.getenv("LLM_PROVIDER", "local")
        model_name = os.getenv("LLM_MODEL", None)
        api_key = os.getenv("LLM_API_KEY", None)
        base_url = os.getenv("LLM_BASE_URL", None)
        threshold = float(os.getenv("CACHE_THRESHOLD", "0.9"))
        ttl = int(os.getenv("CACHE_TTL", "3600"))

        _llm_instance = CachedLLM(
            provider=provider,
            model_name=model_name,
            api_key=api_key,
            base_url=base_url,
            threshold=threshold,
            ttl=ttl
        )
    return _llm_instance

@app.route("/")
def dashboard():
    return render_template("index.html")

@app.route("/query", methods=["POST"])
def query():
    llm = get_llm()
    data = request.json
    prompt = data.get("prompt")
    if not prompt:
        return jsonify({"error": "Prompt is required"}), 400
    
    try:
        result = llm.query(prompt)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/stats", methods=["GET"])
def stats():
    return jsonify(get_llm().get_stats())

@app.route("/config", methods=["GET", "POST"])
def config():
    global _llm_instance
    llm = get_llm()
    
    if request.method == "POST":
        data = request.json
        # Reinitalize with new settings
        _llm_instance = CachedLLM(
            provider=data.get("provider", llm.provider.__class__.__name__.lower().replace("provider", "")),
            model_name=data.get("model_name"),
            api_key=data.get("api_key"),
            base_url=data.get("base_url"),
            threshold=float(data.get("threshold", 0.9)),
            ttl=int(data.get("ttl", 3600))
        )
        return jsonify({"status": "updated"})

    # GET: return current config
    return jsonify({
        "provider": llm.provider.__class__.__name__.lower().replace("provider", ""),
        "model_name": getattr(llm.provider, "model", "local"),
        "threshold": llm.cache.threshold,
        "ttl": llm.ttl
    })

@app.route("/clear", methods=["POST"])
def clear():
    get_llm().clear_cache()
    return jsonify({"status": "cache cleared"})

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
