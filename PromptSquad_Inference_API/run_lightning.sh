#!/bin/bash

# =========================================================================
# EXACT 2026 - LIGHTNING AI DEPLOYMENT SCRIPT
# =========================================================================
#
# Ban tổ chức yêu cầu endpoint có thể phân luồng type1 và type2 và tổng 
# số tham số model nạp vào RAM/VRAM không vượt quá 8B.
#
# Do mô hình của bạn (task1_nl2fol, task1_explain, task2_physics) 
# là các LoRA adapters (kích thước ~80MB/adapter) và đều chia sẻ chung một 
# base model Qwen/Qwen2.5-7B-Instruct. Chúng ta có thể dùng vLLM để load 
# Multi-LoRA. Tổng cộng sẽ tốn ~7.1B tham số (hoàn toàn thỏa mãn < 8B).
#
# CÁCH CHẠY TRÊN LIGHTNING AI STUDIO:
# 
# Bước 1: Mở 1 terminal mới và chạy vLLM server
# -------------------------------------------------------------------------
# (Đảm bảo bạn đã tải base model và các thư mục lora nằm ở đường dẫn tương ứng)
# Giả sử thư mục chứa lora là: /teamspace/studios/this_studio/source_code/models
# Base model là: Qwen/Qwen2.5-7B-Instruct

# Chạy vLLM với cờ --enable-lora và --max-lora-rank để tải multi-lora:
# (Lệnh dưới đây là ví dụ, bạn hãy đổi đường dẫn /teamspace/... cho đúng với Lightning AI của bạn)
#
# python -m vllm.entrypoints.openai.api_server \
#   --model Qwen/Qwen2.5-7B-Instruct \
#   --enable-lora \
#   --lora-modules task1_nl2fol=/teamspace/studios/this_studio/source_code/models/task1_nl2fol \
#                  task1_explain=/teamspace/studios/this_studio/source_code/models/task1_explain \
#                  task2_physics=/teamspace/studios/this_studio/source_code/models/task2_physics \
#   --port 8000

# Bước 2: Mở 1 terminal KHÁC (Terminal thứ 2) và chạy FastAPI Server
# -------------------------------------------------------------------------
# Đầu tiên di chuyển vào thư mục code deploy:
# cd /teamspace/studios/this_studio/deploy-llm-template-main
#
# Chạy uvicorn với port 8080 (hoặc port khác tùy bạn, nhớ mở public endpoint ở góc phải Studio)
# uvicorn main:app --host 0.0.0.0 --port 8080
# 
# Lúc này server sẽ lắng nghe POST request tại:
# https://<lightning-ai-public-url>/predict

echo "Vui lòng mở file run_lightning.sh này để xem hướng dẫn chi tiết cách chạy 2 terminal trên Lightning.ai!"
