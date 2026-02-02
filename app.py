"""Llama-3.1-8B-Instruct WebUI（演示版）

说明：
- 本项目强调“可视化展示 + 可跑通的界面流程”。
- 为避免下载大模型权重与占用显存/磁盘，默认采用“模拟推理(Stub)”模式。
- 若你已在本机准备好模型（例如 Transformers 可加载的权重），可在界面中切换为“真实推理(Experimental)”。

注意：该脚本不会自动下载任何模型文件。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import gradio as gr


Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class ChatTurn:
    role: Role
    content: str


@dataclass
class InferenceConfig:
    model_id: str
    device: str
    dtype: str
    max_new_tokens: int
    temperature: float
    top_p: float
    seed: int
    mode: Literal["stub", "real"]


DEFAULT_MODEL_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"


def _now_ms() -> int:
    return int(time.time() * 1000)


def _fake_generate(messages: List[ChatTurn], cfg: InferenceConfig) -> Tuple[str, Dict[str, Any]]:
    """生成一段可视化友好的“伪输出”，用于演示 UI 流程与结果展示。"""
    user_text = ""
    for t in reversed(messages):
        if t.role == "user":
            user_text = t.content
            break

    # 构造一个“论文式”响应骨架，便于在界面里观察结构化输出
    answer = (
        "（演示输出：未加载真实权重）\n\n"
        "本文对输入问题进行要素拆解，并以自回归生成模型的推断流程为线索，给出可解释的回答草案。"
        "在实际部署中，模型会基于上下文窗口对 token 序列进行逐步扩展，并在每一步以采样策略（如温度与 nucleus）"
        "从条件分布中选取下一个 token。\n\n"
        f"你的输入：{user_text}\n\n"
        "回答（示例）：\n"
        "1）概念界定：将问题归约为可操作的子命题；\n"
        "2）推理路径：给出从前提到结论的中间链路；\n"
        "3）输出约束：保证语气、长度与安全边界的一致性。\n\n"
        "若需要真实推理，请在左侧将模式切换为 real，并确保本机已准备好可加载的模型权重与依赖。"
    )

    metrics = {
        "mode": cfg.mode,
        "model_id": cfg.model_id,
        "ts_ms": _now_ms(),
        "prompt_turns": len(messages),
        "max_new_tokens": cfg.max_new_tokens,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "note": "stub 模式不进行实际 token 采样，仅用于界面演示",
    }
    return answer, metrics


def _real_generate(messages: List[ChatTurn], cfg: InferenceConfig) -> Tuple[str, Dict[str, Any]]:
    """实验性真实推理：不自动下载模型，仅在用户本机已具备权重时可用。"""
    t0 = time.time()

    # 延迟导入，避免没有安装 transformers/torch 时影响 stub 模式运行
    import torch  # type: ignore
    import transformers  # type: ignore

    torch.manual_seed(int(cfg.seed))

    pipe = transformers.pipeline(
        "text-generation",
        model=cfg.model_id,
        device_map="auto" if cfg.device == "auto" else None,
        model_kwargs={"torch_dtype": getattr(torch, cfg.dtype, torch.bfloat16)},
    )

    # 将 turns 转为 transformers 支持的 messages
    msgs = [asdict(t) for t in messages]

    outputs = pipe(
        msgs,
        max_new_tokens=int(cfg.max_new_tokens),
        temperature=float(cfg.temperature),
        top_p=float(cfg.top_p),
    )

    # huggingface pipeline 会返回一组结构，取最后一条 assistant
    generated = outputs[0]["generated_text"][-1]["content"]

    dt = time.time() - t0
    metrics = {
        "mode": cfg.mode,
        "model_id": cfg.model_id,
        "latency_s": round(dt, 3),
        "prompt_turns": len(messages),
        "max_new_tokens": cfg.max_new_tokens,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "note": "real 模式不会自动下载权重；若加载失败请检查本机缓存/本地目录/访问权限",
    }
    return generated, metrics


def run_inference(
    chat: List[List[str]] | None,
    system_prompt: str,
    user_prompt: str,
    model_id: str,
    mode: str,
    device: str,
    dtype: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> Tuple[List[List[str]], str, str]:
    """Gradio 事件函数：更新对话、返回可视化指标 JSON。"""

    chat = chat or []
    turns: List[ChatTurn] = []

    if system_prompt.strip():
        turns.append(ChatTurn(role="system", content=system_prompt.strip()))

    # 历史对话
    for u, a in chat:
        turns.append(ChatTurn(role="user", content=u))
        turns.append(ChatTurn(role="assistant", content=a))

    # 新输入
    turns.append(ChatTurn(role="user", content=user_prompt))

    cfg = InferenceConfig(
        model_id=model_id.strip() or DEFAULT_MODEL_ID,
        device=device,
        dtype=dtype,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        mode="real" if mode == "real" else "stub",
    )

    if cfg.mode == "real":
        answer, metrics = _real_generate(turns, cfg)
    else:
        answer, metrics = _fake_generate(turns, cfg)

    chat = chat + [[user_prompt, answer]]
    metrics_json = json.dumps(metrics, ensure_ascii=False, indent=2)

    # 清空输入框
    return chat, "", metrics_json


def build_demo() -> gr.Blocks:
    theme = gr.themes.Soft(
        primary_hue="orange",
        secondary_hue="purple",
        neutral_hue="slate",
        radius_size=gr.themes.sizes.radius_md,
        font=["ui-sans-serif", "system-ui", "Segoe UI", "PingFang SC", "Microsoft YaHei"],
    )

    with gr.Blocks(title="Llama-3.1-8B-Instruct WebUI") as demo:
        gr.Markdown(
            """
            # Llama-3.1-8B-Instruct WebUI（演示）

            本界面用于展示“指令微调大语言模型”的交互式推断流程与结果可视化。默认模式为 **stub**，用于在不下载权重的前提下完整呈现前端交互。
            """
        )

        with gr.Row(equal_height=True):
            with gr.Column(scale=5):
                chatbot = gr.Chatbot(
                    label="对话记录",
                    height=420,
                )
                user_prompt = gr.Textbox(
                    label="用户输入",
                    placeholder="请输入一段指令或问题（演示模式不会调用真实模型）…",
                    lines=3,
                )
                run_btn = gr.Button("生成/推理", variant="primary")
                clear_btn = gr.Button("清空对话")

            with gr.Column(scale=4):
                gr.Markdown("""## 推断配置

此处的参数与主流自回归生成推断一致：温度控制分布平滑度，top-p 实现 nucleus sampling，max_new_tokens 约束输出长度。""")

                system_prompt = gr.Textbox(
                    label="System Prompt（系统指令）",
                    value="你是一个严谨的学术助理，回答需结构清晰、论证充分。",
                    lines=3,
                )

                model_id = gr.Textbox(
                    label="Model ID（不自动下载）",
                    value=DEFAULT_MODEL_ID,
                )

                mode = gr.Radio(
                    choices=[("stub（不加载权重）", "stub"), ("real（实验：需本机已具备权重）", "real")],
                    value="stub",
                    label="推理模式",
                )

                with gr.Row():
                    device = gr.Dropdown(
                        label="device",
                        choices=["auto", "cpu"],
                        value="auto",
                    )
                    dtype = gr.Dropdown(
                        label="dtype",
                        choices=["bfloat16", "float16", "float32"],
                        value="bfloat16",
                    )

                max_new_tokens = gr.Slider(16, 512, value=256, step=1, label="max_new_tokens")
                temperature = gr.Slider(0.0, 2.0, value=0.7, step=0.05, label="temperature")
                top_p = gr.Slider(0.05, 1.0, value=0.9, step=0.05, label="top_p")
                seed = gr.Number(value=42, precision=0, label="seed")

                metrics = gr.Code(label="可视化指标（JSON）", value="{}", language="json")

        def _clear():
            return [], "{}"

        run_btn.click(
            fn=run_inference,
            inputs=[
                chatbot,
                system_prompt,
                user_prompt,
                model_id,
                mode,
                device,
                dtype,
                max_new_tokens,
                temperature,
                top_p,
                seed,
            ],
            outputs=[chatbot, user_prompt, metrics],
        )

        user_prompt.submit(
            fn=run_inference,
            inputs=[
                chatbot,
                system_prompt,
                user_prompt,
                model_id,
                mode,
                device,
                dtype,
                max_new_tokens,
                temperature,
                top_p,
                seed,
            ],
            outputs=[chatbot, user_prompt, metrics],
        )

        clear_btn.click(fn=_clear, inputs=[], outputs=[chatbot, metrics])

        gr.Markdown(
            """
            ### 说明

            本项目在工程实现上刻意将“界面可用性”与“权重下载/部署”解耦：前者用于教学、评审与快速演示，后者通常受制于网络、权限与硬件资源。
            因此，默认 stub 模式可在完全离线或受限网络环境下运行并展示结果格式。
            """
        )

    return demo


if __name__ == "__main__":
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    demo = build_demo()
    port = int(os.environ.get("PORT", "7865"))
    demo.launch(server_name="127.0.0.1", server_port=port, theme=gr.themes.Soft(primary_hue="orange", secondary_hue="purple", neutral_hue="slate"))
