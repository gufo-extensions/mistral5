# Mistral 5 Nano (NemoChonk Nano 95B-A7B) source extension.

gufo_extension_target(
  NAME gufo_mistral5
  SOURCES
    config.cpp
    tekken.cpp
    python_json.cpp
    chat_template.cpp
    quant.cpp
    weights.cpp
    checkpoint.cpp
    gguf_model.cpp
    tool_calls.cpp
    vision_image.cpp
    vision_prompt.cpp
    probe.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    ICU::uc
)

if(TARGET gufo_mistral5)
  target_include_directories(gufo_mistral5 PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
  )
  if(ENGINE_ENABLE_HIP)
    target_compile_definitions(gufo_mistral5 PRIVATE ENGINE_ENABLE_HIP=1)
  endif()
  # The image resize mirrors OpenCV's separate float products and sums; a
  # build with -march=native must not fuse them.
  target_compile_options(gufo_mistral5 PRIVATE -ffp-contract=off)
endif()

# Device side: the weight upload, the trunk kernels and the sessions.
gufo_extension_target(
  NAME gufo_mistral5_hip
  SOURCES
    kernels/rocm/device_model.cpp
    engine.cpp
    vision_encoder.cpp
    continuation_layout.cpp
    continuation_adapter.cpp
  LINK_LIBRARIES
    gufo_mistral5
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_cache
    gufo_ext_hip
    hip::host
)
if(TARGET gufo_mistral5_hip)
  gufo_extension_hip_sources(gufo_mistral5_hip
    SOURCES
      kernels/rocm/draft_head.hip
      kernels/rocm/head_screen.hip
      kernels/rocm/gemm.hip
      kernels/rocm/gguf_repack.hip
      kernels/rocm/kernels.hip
      kernels/rocm/vision.hip
    # HIP's __fmul_rn and __fadd_rn are plain operators: without
    # -ffp-contract=off the compiler fuses them into FMAs where it likes, and
    # the roundings the kernels spell out (to mirror the reference) and the
    # results then depend on the compiler. Fused steps are written as fmaf.
    OPTIONS
      -O3 -ffp-contract=off -Wno-unused-command-line-argument
  )
  target_include_directories(gufo_mistral5_hip PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
  )
endif()

# The text provider: runner, drivers and registration.
gufo_extension_target(
  NAME gufo_mistral5_text
  SOURCES
    runner.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_mistral5_hip
    gufo_mistral5
    gufo_ext_cache
    gufo_ext_runtime
    gufo_ext_hip
    hip::host
)

# gufo_ext_runtime only declares the public services; these link their
# implementations into executables that stand apart from `gufo`.
set(_gufo_mistral5_test_libs gufo_ext_core gufo_ext_cache)
if(ENGINE_ENABLE_HIP)
  list(APPEND _gufo_mistral5_test_libs gufo_ext_hip)
endif()

gufo_extension_target(
  NAME mistral5_config_test
  SOURCES
    tests/config_test.cpp
  LINK_LIBRARIES
    gufo_mistral5
    gufo_ext_runtime
    ${_gufo_mistral5_test_libs}
)
if(TARGET mistral5_config_test)
  add_test(NAME mistral5.config COMMAND mistral5_config_test)
  set_tests_properties(mistral5.config PROPERTIES LABELS "mistral5;cpu")
endif()

gufo_extension_target(
  NAME mistral5_probe_test
  SOURCES
    tests/probe_test.cpp
  LINK_LIBRARIES
    gufo_mistral5
    gufo_ext_runtime
    ${_gufo_mistral5_test_libs}
)
if(TARGET mistral5_probe_test)
  add_test(NAME mistral5.probe COMMAND mistral5_probe_test)
  set_tests_properties(mistral5.probe PROPERTIES
    LABELS "mistral5;cpu;external-model"
    SKIP_RETURN_CODE 77)
endif()

set(_gufo_mistral5_fixtures "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")

gufo_extension_target(
  NAME mistral5_tekken_test
  SOURCES
    tests/tekken_test.cpp
  LINK_LIBRARIES
    gufo_mistral5
    gufo_ext_runtime
    ${_gufo_mistral5_test_libs}
)
if(TARGET mistral5_tekken_test)
  target_compile_definitions(mistral5_tekken_test PRIVATE
    GUFO_MISTRAL5_TEKKEN_GOLDEN="${_gufo_mistral5_fixtures}/tekken_golden.json")
  add_test(NAME mistral5.pretokenizer COMMAND mistral5_tekken_test pieces)
  set_tests_properties(mistral5.pretokenizer PROPERTIES
    LABELS "mistral5;cpu;tokenizer")
  add_test(NAME mistral5.tokenizer COMMAND mistral5_tekken_test encode)
  set_tests_properties(mistral5.tokenizer PROPERTIES
    LABELS "mistral5;cpu;tokenizer;external-model"
    SKIP_RETURN_CODE 77)
endif()

gufo_extension_target(
  NAME mistral5_gguf_test
  SOURCES
    tests/gguf_test.cpp
  LINK_LIBRARIES
    gufo_mistral5
    gufo_ext_runtime
    ${_gufo_mistral5_test_libs}
)
if(TARGET mistral5_gguf_test)
  add_test(NAME mistral5.gguf COMMAND mistral5_gguf_test)
  set_tests_properties(mistral5.gguf PROPERTIES
    LABELS "mistral5;cpu;external-model"
    SKIP_RETURN_CODE 77)
endif()

gufo_extension_target(
  NAME mistral5_chat_template_test
  SOURCES
    tests/chat_template_test.cpp
  LINK_LIBRARIES
    gufo_mistral5
    gufo_ext_runtime
    ${_gufo_mistral5_test_libs}
)
if(TARGET mistral5_chat_template_test)
  target_compile_definitions(mistral5_chat_template_test PRIVATE
    GUFO_MISTRAL5_CHAT_GOLDEN="${_gufo_mistral5_fixtures}/chat_golden.json")
  add_test(NAME mistral5.python_json COMMAND mistral5_chat_template_test json)
  set_tests_properties(mistral5.python_json PROPERTIES
    LABELS "mistral5;cpu;tokenizer")
  add_test(NAME mistral5.chat_template COMMAND mistral5_chat_template_test chat)
  set_tests_properties(mistral5.chat_template PROPERTIES
    LABELS "mistral5;cpu;tokenizer;external-model"
    SKIP_RETURN_CODE 77)
endif()

gufo_extension_target(
  NAME mistral5_checkpoint_test
  SOURCES
    tests/checkpoint_test.cpp
  LINK_LIBRARIES
    gufo_mistral5
    gufo_ext_runtime
    ${_gufo_mistral5_test_libs}
)
if(TARGET mistral5_checkpoint_test)
  target_compile_definitions(mistral5_checkpoint_test PRIVATE
    GUFO_MISTRAL5_MXFP8_GOLDEN="${_gufo_mistral5_fixtures}/mxfp8_golden.json")
  add_test(NAME mistral5.quant COMMAND mistral5_checkpoint_test quant)
  set_tests_properties(mistral5.quant PROPERTIES LABELS "mistral5;cpu")
  add_test(NAME mistral5.checkpoint COMMAND mistral5_checkpoint_test checkpoint)
  set_tests_properties(mistral5.checkpoint PROPERTIES
    LABELS "mistral5;cpu;external-model"
    SKIP_RETURN_CODE 77)
endif()

gufo_extension_target(
  NAME mistral5_tool_calls_test
  SOURCES
    tests/tool_calls_test.cpp
  LINK_LIBRARIES
    gufo_mistral5
    gufo_ext_runtime
    ${_gufo_mistral5_test_libs}
)
if(TARGET mistral5_tool_calls_test)
  add_test(NAME mistral5.tool_calls COMMAND mistral5_tool_calls_test)
  set_tests_properties(mistral5.tool_calls PROPERTIES LABELS "mistral5;cpu")
endif()

gufo_extension_target(
  NAME mistral5_vision_test
  SOURCES
    tests/vision_test.cpp
  LINK_LIBRARIES
    gufo_mistral5
    gufo_ext_runtime
    ${_gufo_mistral5_test_libs}
)
if(TARGET mistral5_vision_test)
  target_compile_definitions(mistral5_vision_test PRIVATE
    GUFO_MISTRAL5_VISION_GOLDEN="${_gufo_mistral5_fixtures}/vision_golden.json")
  add_test(NAME mistral5.vision_preprocess
    COMMAND mistral5_vision_test preprocess)
  set_tests_properties(mistral5.vision_preprocess PROPERTIES
    LABELS "mistral5;cpu;vision")
  add_test(NAME mistral5.vision_prompt COMMAND mistral5_vision_test prompt)
  set_tests_properties(mistral5.vision_prompt PROPERTIES
    LABELS "mistral5;cpu;vision;tokenizer;external-model"
    SKIP_RETURN_CODE 77)
endif()

# The vision encoder against the CPU reference's fixture; `probe` times it
# and compares with tools/reference/vision.py --save.
gufo_extension_target(
  NAME mistral5_vision_encoder_test
  SOURCES
    tests/vision_encoder_test.cpp
  LINK_LIBRARIES
    gufo_mistral5_hip
    gufo_mistral5
    gufo_ext_runtime
    hip::host
    ${_gufo_mistral5_test_libs}
)
if(TARGET mistral5_vision_encoder_test)
  target_compile_definitions(mistral5_vision_encoder_test PRIVATE
    GUFO_MISTRAL5_VISION_GOLDEN="${_gufo_mistral5_fixtures}/vision_golden.json")
  add_test(NAME mistral5.vision COMMAND mistral5_vision_encoder_test fixture)
  set_tests_properties(mistral5.vision PROPERTIES
    LABELS "mistral5;hip;gpu;gfx1151;vision;external-model"
    SKIP_RETURN_CODE 77)
endif()

# The trunk against the CPU reference's fixture and against itself.
gufo_extension_target(
  NAME mistral5_forward_test
  SOURCES
    tests/forward_test.cpp
  LINK_LIBRARIES
    gufo_mistral5_hip
    gufo_mistral5
    gufo_ext_runtime
    hip::host
    ${_gufo_mistral5_test_libs}
)
if(TARGET mistral5_forward_test)
  target_compile_definitions(mistral5_forward_test PRIVATE
    GUFO_MISTRAL5_FORWARD_GOLDEN="${_gufo_mistral5_fixtures}/forward_golden.json")
  # With the reference's BF16 matrices, and with their MXINT8 copies (the
  # default weights).
  add_test(NAME mistral5.forward
    COMMAND mistral5_forward_test --weights bf16)
  add_test(NAME mistral5.forward_mxint8
    COMMAND mistral5_forward_test --weights mxint8)
  set_tests_properties(mistral5.forward mistral5.forward_mxint8 PROPERTIES
    LABELS "mistral5;hip;gpu;gfx1151;external-model"
    SKIP_RETURN_CODE 77)
endif()

# The matrix products without the model: check, or bench at the model's
# shapes.
gufo_extension_target(
  NAME mistral5_products_test
  SOURCES
    tests/products_test.cpp
  LINK_LIBRARIES
    gufo_mistral5_hip
    gufo_mistral5
    gufo_ext_runtime
    hip::host
    ${_gufo_mistral5_test_libs}
)
if(TARGET mistral5_products_test)
  add_test(NAME mistral5.products COMMAND mistral5_products_test check)
  set_tests_properties(mistral5.products PROPERTIES
    LABELS "mistral5;hip;gpu;gfx1151")
endif()

# The trunk against the CPU reference (tools/reference/forward.py --save),
# built on request.
gufo_extension_target(
  NAME mistral5_forward_probe
  SOURCES
    tests/forward_probe.cpp
  LINK_LIBRARIES
    gufo_mistral5_hip
    gufo_mistral5
    gufo_ext_runtime
    hip::host
    ${_gufo_mistral5_test_libs}
)
if(TARGET mistral5_forward_probe)
  set_target_properties(mistral5_forward_probe PROPERTIES EXCLUDE_FROM_ALL ON)
endif()

# MTP drafting speed and acceptance on the model (greedy), built on request.
gufo_extension_target(
  NAME mistral5_mtp_bench
  SOURCES
    tests/mtp_bench.cpp
  LINK_LIBRARIES
    gufo_mistral5_hip
    gufo_mistral5
    gufo_ext_runtime
    hip::host
    ${_gufo_mistral5_test_libs}
)
if(TARGET mistral5_mtp_bench)
  set_target_properties(mistral5_mtp_bench PROPERTIES EXCLUDE_FROM_ALL ON)
endif()

# The MXINT8 weights against the BF16 weights over texts (KL divergence,
# top-1 agreement, perplexity), built on request.
gufo_extension_target(
  NAME mistral5_weights_probe
  SOURCES
    tests/weights_probe.cpp
  LINK_LIBRARIES
    gufo_mistral5_hip
    gufo_mistral5
    gufo_ext_runtime
    hip::host
    ${_gufo_mistral5_test_libs}
)
if(TARGET mistral5_weights_probe)
  set_target_properties(mistral5_weights_probe PROPERTIES EXCLUDE_FROM_ALL ON)
endif()
