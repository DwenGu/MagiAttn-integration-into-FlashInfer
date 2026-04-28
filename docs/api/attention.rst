.. _apiattention:

FlashInfer Attention Kernels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~


flashinfer.decode
=================

.. currentmodule:: flashinfer.decode

Single Request Decoding
-----------------------

.. autosummary::
    :toctree: ../generated

    single_decode_with_kv_cache

Batch Decoding
--------------

.. autosummary::
    :toctree: ../generated

    cudnn_batch_decode_with_kv_cache
    trtllm_batch_decode_with_kv_cache

.. autoclass:: BatchDecodeWithPagedKVCacheWrapper
    :members:
    :exclude-members: begin_forward, end_forward, forward, forward_return_lse

    .. automethod:: __init__

.. autoclass:: CUDAGraphBatchDecodeWithPagedKVCacheWrapper
    :members:

    .. automethod:: __init__


XQA
---

.. currentmodule:: flashinfer.xqa

.. autosummary::
    :toctree: ../generated

    xqa
    xqa_mla

flashinfer.prefill
==================

Attention kernels for prefill & append attention in both single request and batch serving setting.

.. currentmodule:: flashinfer.prefill

Single Request Prefill/Append Attention
---------------------------------------

.. autosummary::
    :toctree: ../generated

    single_prefill_with_kv_cache
    single_prefill_with_kv_cache_return_lse

Batch Prefill/Append Attention
------------------------------

.. autosummary::
    :toctree: ../generated

    cudnn_batch_prefill_with_kv_cache
    trtllm_batch_context_with_kv_cache

.. autoclass:: BatchPrefillWithPagedKVCacheWrapper
    :members:
    :exclude-members: begin_forward, end_forward, forward, forward_return_lse

    .. automethod:: __init__

.. autoclass:: BatchPrefillWithRaggedKVCacheWrapper
    :members:
    :exclude-members: begin_forward, end_forward, forward, forward_return_lse

    .. automethod:: __init__

MagiAttention FFA Backend
-------------------------

``single_prefill_with_kv_cache`` and
``BatchPrefillWithRaggedKVCacheWrapper`` can route prefill attention through
MagiAttention Flex-Flash-Attention by setting ``backend="ffa"``. This is an
optional integration and requires ``magi_attention`` to be installed in the
runtime environment. The installed MagiAttention package must expose
``magi_attention.functional.flex_flash_attn.flex_flash_attn_func``; downstream
deployments should pin a validated MagiAttention build until FlashInfer CI covers
this optional dependency directly.

The FFA backend supports causal and full prefill masks. It does not currently
support in-kernel RoPE/ALiBi, sliding-window attention, custom masks, FP8
inputs, CUDA Graph capture, or custom JIT modules. For heterogeneous FFA-native
mask types, use ``flashinfer.ffa_kernels.BatchPrefillFFAWrapper`` directly with
``q_ranges``, ``k_ranges``, and ``attn_type_map``.

Distributed Context Parallel support is available through the explicit module
``flashinfer.ffa_kernels.dist``. Users should initialize
``torch.distributed`` themselves with a NCCL process group and pass the
context-parallel group to the CP helpers.


flashinfer.ffa_kernels
======================

MagiAttention FFA helper APIs are exposed through ``flashinfer.ffa_kernels``.

.. currentmodule:: flashinfer.ffa_kernels

.. autosummary::
    :toctree: ../generated

    flex_prefill
    causal_prefill
    varlen_causal_prefill
    causal_ranges
    full_ranges
    varlen_causal_ranges

.. autoclass:: BatchPrefillFFAWrapper
    :members:

    .. automethod:: __init__

flashinfer.ffa_kernels.dist
---------------------------

.. currentmodule:: flashinfer.ffa_kernels.dist

.. autosummary::
    :toctree: ../generated

    create_varlen_key
    create_flex_key
    dispatch
    calc_attn
    undispatch
    get_position_ids
    compute_pad_size
    varlen_causal_prefill
    get_default_dist_config


flashinfer.mla
==============

MLA (Multi-head Latent Attention) is an attention mechanism proposed in DeepSeek series of models (
`DeepSeek-V2 <https://arxiv.org/abs/2405.04434>`_, `DeepSeek-V3 <https://arxiv.org/abs/2412.19437>`_,
and `DeepSeek-R1 <https://arxiv.org/abs/2501.12948>`_).

.. currentmodule:: flashinfer.mla

PageAttention for MLA
---------------------

.. autosummary::
    :toctree: ../generated

    trtllm_batch_decode_with_kv_cache_mla

.. autoclass:: BatchMLAPagedAttentionWrapper
    :members:

    .. automethod:: __init__
