### Changed: Qwen4 35B decode and verify launches round their own BF16 boundaries

- **Changed: the BF16-recipe MoE decode no longer launches `bf16_round_trip_f32` around the router,
  the shared expert and the routed gate/up (exact gfx1201, bit-identical output).** The 35B decode
  step ran seven of those launches per MoE layer, 280 per token. The routed gate/up GEMV
  (`gemv_mq4g256v2_moe_gate_up_k8_indexed_bf16rt`) and the wave64 router
  (`moe_router_softmax_topk_k8_wave64_bf16rt`) round the values they read or store through BF16 in
  the same instructions; the shared selector and the shared gate/up were already rounded by the
  activation that reads them, so their separate passes are gone. The few-row verify window rounds
  the router's logits and top-k weights inside `moe_router_softmax_topk_k8_wave_bf16rt` the same
  way (two launches per layer); where the window also folds its scatter into the router launch, that
  fused launch has the same twin (`moe_route_scatter_k8_wave_bf16rt`). At the one-row decode shape (M=1024, K=2048) the routed gate/up
  takes the no-LDS arm of the same source with the rounds in its store
  (`gemv_mq4g256v2_moe_gate_up_k8_indexed_k2048_nolds_bf16rt_gfx1201`), so it stays bitwise the
  no-LDS gate/up followed by the two rounds. Every fused entry is a macro-gated twin of the existing kernel
  source, so the plain entries and their code objects are unchanged.
