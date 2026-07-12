$env:MODEL_API_KEY="<set-in-environment>"
$env:MODEL_URL="http://localhost:8080/v1"
$env:GROUND_API_KEY="<set-in-environment>"
$env:GROUND_URL="https://api.chatanywhere.tech/v1"
$env:SILICONFLOW_API_KEY="<set-in-environment>"
$env:QWEN_API_KEY="<set-in-environment>"

D:\develop\miniconda3\envs\osworld\python.exe -m gui_agents.cli_app `
  --provider openai `
  --model gpt-5.2 `
  --model_url $env:MODEL_URL `
  --model_api_key $env:MODEL_API_KEY `
  --ground_provider openai `
  --ground_url $env:GROUND_URL `
  --ground_api_key $env:GROUND_API_KEY `
  --ground_model claude-sonnet-4-5-20250514 `
  --grounding_width 1280 `
  --grounding_height 720 `
  --enable_cu_retrieval `
  --cu_retrieval_mode dual

# Intent-only ablation:
# --cu_retrieval_mode intent_only
