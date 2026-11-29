defmodule Bumblebee.Audio.Qwen3TTSTokenizer do
  alias Bumblebee.Shared

  options =
    [
      codebook_size: [
        default: 2048,
        doc: "the number of entries in each codebook"
      ],
      codebook_dim: [
        default: 512,
        doc: "the dimensionality of the quantized representation, before the convolution"
      ],
      num_quantizers: [
        default: 16,
        doc: "the number of codebooks, which is the number of codes in each frame"
      ],
      num_semantic_quantizers: [
        default: 1,
        doc: "the number of leading codebooks with their own output projection"
      ],
      latent_dim: [
        default: 1024,
        doc: "the dimensionality of the representation between the transformer and the vocoder"
      ],
      hidden_size: [
        default: 512,
        doc: "the dimensionality of the transformer hidden layers"
      ],
      intermediate_size: [
        default: 1024,
        doc: "the dimensionality of the transformer intermediate layers"
      ],
      num_blocks: [
        default: 8,
        doc: "the number of Transformer blocks"
      ],
      num_attention_heads: [
        default: 16,
        doc: "the number of attention heads for each attention layer"
      ],
      num_key_value_heads: [
        default: 16,
        doc: "the number of key value heads for each attention layer"
      ],
      attention_head_size: [
        default: 64,
        doc: "the size of the key, value, and query projection per attention head"
      ],
      attention_window_size: [
        default: 72,
        doc: "the number of frames each frame attends to, including itself"
      ],
      activation: [
        default: :silu,
        doc: "the activation function of the transformer"
      ],
      rotary_embedding_base: [
        default: 10_000,
        doc: "base for computing rotary embedding frequency"
      ],
      max_positions: [
        default: 8000,
        doc: "the maximum number of frames the transformer can process"
      ],
      layer_norm_epsilon: [
        default: 1.0e-5,
        doc: "the epsilon used by RMS normalization layers"
      ],
      upsampling_ratios: [
        default: [2, 2],
        doc: "the upsampling factors applied right after the transformer"
      ],
      upsample_rates: [
        default: [8, 5, 4, 3],
        doc: "the upsampling factors of the vocoder blocks"
      ],
      decoder_dim: [
        default: 1536,
        doc: "the number of channels entering the vocoder blocks, halved by each block"
      ],
      sample_rate: [
        default: 24_000,
        doc: "the sampling rate of the output waveform"
      ]
    ] ++ Shared.common_options([:rotary_embedding_scaling_strategy])

  @moduledoc """
  The speech tokenizer of Qwen3-TTS at 12.5 frames per second.

  It turns frames of audio codes into a waveform. Encoding audio into
  codes is not implemented.

  ## Architectures

    * `:decoder` - decodes audio codes into a waveform

  ## Inputs

    * `"audio_codes"` - `{batch_size, num_frames, num_quantizers}`

      One code from each codebook for every frame.

  ## Outputs

    * `"waveform"` - `{batch_size, num_frames * upsampling}`

      The waveform, with every sample in [-1, 1], where `upsampling` is
      the product of `:upsampling_ratios` and `:upsample_rates`.

  ## Configuration

  #{Shared.options_doc(options)}
  """

  defstruct [architecture: :decoder] ++ Shared.option_defaults(options)

  @behaviour Bumblebee.ModelSpec
  @behaviour Bumblebee.Configurable

  import Bumblebee.Utils.Model, only: [join: 2]

  alias Bumblebee.Layers

  @impl true
  def architectures(), do: [:decoder]

  @impl true
  def config(spec, opts) do
    Shared.put_config_attrs(spec, opts)
  end

  @impl true
  def input_template(spec) do
    %{"audio_codes" => Nx.template({1, 1, spec.num_quantizers}, :s64)}
  end

  @impl true
  def model(%__MODULE__{architecture: :decoder} = spec) do
    audio_codes = Axon.input("audio_codes", shape: {nil, nil, spec.num_quantizers})

    waveform =
      audio_codes
      |> quantizer(spec, name: "quantizer")
      |> causal_conv(spec.latent_dim, 3, name: "pre_conv")
      |> transformer(spec, name: "transformer")
      |> upsample(spec, name: "upsample")
      |> vocoder(spec, name: "vocoder")
      |> Axon.nx(fn waveform -> waveform |> Nx.squeeze(axes: [-1]) |> Nx.clip(-1, 1) end)

    Layers.output(%{waveform: waveform})
  end

  defp quantizer(audio_codes, spec, opts) do
    name = opts[:name]
    dimension = div(spec.codebook_dim, 2)

    semantic =
      codebooks(audio_codes, 0..(spec.num_semantic_quantizers - 1), dimension, spec,
        name: join(name, "semantic")
      )

    acoustic =
      codebooks(
        audio_codes,
        spec.num_semantic_quantizers..(spec.num_quantizers - 1),
        dimension,
        spec,
        name: join(name, "acoustic")
      )

    Axon.add(semantic, acoustic)
  end

  defp codebooks(audio_codes, quantizers, dimension, spec, opts) do
    name = opts[:name]

    quantizers
    |> Enum.with_index()
    |> Enum.map(fn {quantizer, index} ->
      audio_codes
      |> Axon.nx(& &1[[.., .., quantizer]])
      |> Axon.embedding(spec.codebook_size, dimension, name: join(name, "codebooks.#{index}"))
    end)
    |> Axon.add()
    |> Axon.conv(spec.codebook_dim,
      kernel_size: 1,
      use_bias: false,
      channels: :last,
      name: join(name, "output_projection")
    )
  end

  defp transformer(hidden_state, spec, opts) do
    name = opts[:name]

    hidden_state =
      Axon.dense(hidden_state, spec.hidden_size, name: join(name, "input_projection"))

    position_ids = Layers.default_position_ids(hidden_state)

    outputs =
      Layers.Transformer.blocks(
        hidden_state,
        [num_blocks: spec.num_blocks, name: join(name, "blocks")],
        fn hidden_state, block ->
          name = block.name
          shortcut = hidden_state

          {hidden_state, attention, self_attention_cache} =
            hidden_state
            |> Layers.rms_norm(
              epsilon: spec.layer_norm_epsilon,
              name: join(name, "self_attention_norm")
            )
            |> Layers.Transformer.self_attention(block,
              num_heads: spec.num_attention_heads,
              num_key_value_heads: spec.num_key_value_heads,
              hidden_size: spec.hidden_size,
              attention_head_size: spec.attention_head_size,
              causal: true,
              attention_window_size:
                {spec.attention_window_size - 1, spec.attention_window_size - 1},
              rotary_embedding: [
                position_ids: position_ids,
                max_positions: spec.max_positions,
                base: spec.rotary_embedding_base,
                scaling_strategy: spec.rotary_embedding_scaling_strategy
              ],
              query_use_bias: false,
              key_use_bias: false,
              value_use_bias: false,
              output_use_bias: false,
              name: join(name, "self_attention")
            )

          hidden_state =
            hidden_state
            |> Layers.scale(name: join(name, "self_attention_scale"))
            |> Axon.add(shortcut)

          shortcut = hidden_state

          hidden_state =
            hidden_state
            |> Layers.rms_norm(epsilon: spec.layer_norm_epsilon, name: join(name, "output_norm"))
            |> Layers.Transformer.gated_ffn(spec.intermediate_size, spec.hidden_size,
              activation: spec.activation,
              name: join(name, "ffn")
            )
            |> Layers.scale(name: join(name, "ffn_scale"))
            |> Axon.add(shortcut)

          %{
            hidden_state: hidden_state,
            attention: attention,
            self_attention_cache: self_attention_cache
          }
        end
      )

    outputs.hidden_state
    |> Layers.rms_norm(epsilon: spec.layer_norm_epsilon, name: join(name, "output_norm"))
    |> Axon.dense(spec.latent_dim, name: join(name, "output_projection"))
  end

  defp upsample(hidden_state, spec, opts) do
    name = opts[:name]

    spec.upsampling_ratios
    |> Enum.with_index()
    |> Enum.reduce(hidden_state, fn {ratio, index}, hidden_state ->
      name = join(name, index)

      hidden_state
      |> causal_conv_transpose(spec.latent_dim, ratio, ratio, name: join(name, "conv"))
      |> convnext_block(spec.latent_dim, name: join(name, "convnext"))
    end)
  end

  defp convnext_block(hidden_state, dim, opts) do
    name = opts[:name]

    hidden_state
    |> causal_conv(dim, 7, feature_group_size: dim, name: join(name, "depthwise_conv"))
    |> Axon.layer_norm(epsilon: 1.0e-6, name: join(name, "norm"))
    |> Axon.dense(4 * dim, name: join(name, "intermediate"))
    |> Axon.gelu()
    |> Axon.dense(dim, name: join(name, "output"))
    |> Layers.scale(name: join(name, "scale"))
    |> Axon.add(hidden_state)
  end

  defp vocoder(hidden_state, spec, opts) do
    name = opts[:name]

    hidden_state = causal_conv(hidden_state, spec.decoder_dim, 7, name: join(name, "input_conv"))

    hidden_state =
      spec.upsample_rates
      |> Enum.with_index()
      |> Enum.reduce(hidden_state, fn {rate, index}, hidden_state ->
        name = join(name, "blocks.#{index}")
        out_dim = div(spec.decoder_dim, 2 ** (index + 1))

        hidden_state =
          hidden_state
          |> snake_beta(name: join(name, "activation"))
          |> causal_conv_transpose(out_dim, 2 * rate, rate, name: join(name, "conv"))

        [1, 3, 9]
        |> Enum.with_index()
        |> Enum.reduce(hidden_state, fn {dilation, unit}, hidden_state ->
          residual_unit(hidden_state, out_dim, dilation,
            name: join(name, "residual_units.#{unit}")
          )
        end)
      end)

    hidden_state
    |> snake_beta(name: join(name, "output_activation"))
    |> causal_conv(1, 7, name: join(name, "output_conv"))
  end

  defp residual_unit(hidden_state, dim, dilation, opts) do
    name = opts[:name]

    hidden_state
    |> snake_beta(name: join(name, "activation_1"))
    |> causal_conv(dim, 7, kernel_dilation: dilation, name: join(name, "conv_1"))
    |> snake_beta(name: join(name, "activation_2"))
    |> causal_conv(dim, 1, name: join(name, "conv_2"))
    |> Axon.add(hidden_state)
  end

  defp causal_conv(hidden_state, units, kernel_size, opts) do
    dilation = opts[:kernel_dilation] || 1

    Axon.conv(hidden_state, units,
      kernel_size: kernel_size,
      kernel_dilation: dilation,
      feature_group_size: opts[:feature_group_size] || 1,
      padding: [{(kernel_size - 1) * dilation, 0}],
      channels: :last,
      name: opts[:name]
    )
  end

  # Keeps the first frames * stride outputs, as the reference trims kernel_size - stride from the right
  defp causal_conv_transpose(hidden_state, units, kernel_size, stride, opts) do
    Axon.conv_transpose(hidden_state, units,
      kernel_size: kernel_size,
      strides: stride,
      padding: [{kernel_size - 1, stride - 1}],
      channels: :last,
      name: opts[:name]
    )
  end

  # x + sin²(x · exp(alpha)) / exp(beta), per channel
  defp snake_beta(hidden_state, opts) do
    name = opts[:name]
    shape = fn input_shape -> {elem(input_shape, tuple_size(input_shape) - 1)} end
    alpha = Axon.param("alpha", shape, initializer: :zeros)
    beta = Axon.param("beta", shape, initializer: :zeros)

    Axon.layer(&snake_beta_impl/4, [hidden_state, alpha, beta], name: name, op_name: :snake_beta)
  end

  defp snake_beta_impl(input, alpha, beta, _opts) do
    alpha = Nx.exp(alpha)
    beta = Nx.exp(beta)
    sin = Nx.sin(Nx.multiply(input, alpha))
    Nx.add(input, Nx.multiply(Nx.divide(1, Nx.add(beta, 1.0e-9)), Nx.multiply(sin, sin)))
  end

  defimpl Bumblebee.HuggingFace.Transformers.Config do
    def load(spec, data) do
      import Shared.Converters

      decoder = Map.fetch!(data, "decoder_config")

      opts =
        convert!(decoder,
          codebook_size: {"codebook_size", number()},
          codebook_dim: {"codebook_dim", number()},
          num_quantizers: {"num_quantizers", number()},
          num_semantic_quantizers: {"num_semantic_quantizers", number()},
          latent_dim: {"latent_dim", number()},
          hidden_size: {"hidden_size", number()},
          intermediate_size: {"intermediate_size", number()},
          num_blocks: {"num_hidden_layers", number()},
          num_attention_heads: {"num_attention_heads", number()},
          num_key_value_heads: {"num_key_value_heads", number()},
          attention_head_size: {"head_dim", number()},
          attention_window_size: {"sliding_window", number()},
          activation: {"hidden_act", activation()},
          max_positions: {"max_position_embeddings", number()},
          layer_norm_epsilon: {"rms_norm_eps", number()},
          upsampling_ratios: {"upsampling_ratios", list(number())},
          upsample_rates: {"upsample_rates", list(number())},
          decoder_dim: {"decoder_dim", number()}
        ) ++
          Shared.rotary_embedding_options_from_transformers(decoder) ++
          convert!(data, sample_rate: {"output_sample_rate", number()})

      @for.config(spec, opts)
    end
  end

  defimpl Bumblebee.HuggingFace.Transformers.Model do
    def params_mapping(spec) do
      codebook = fn source ->
        %{
          "kernel" =>
            {[{source, "embedding_sum"}, {source, "cluster_usage"}],
             fn [sum, usage] -> Nx.divide(sum, Nx.new_axis(Nx.max(usage, 1.0e-5), -1)) end}
        }
      end

      num_upsampling = length(spec.upsampling_ratios)
      num_blocks = length(spec.upsample_rates)

      # PyTorch's transposed convolution flips the kernel relative to Axon's
      conv_transpose = fn source ->
        %{
          "kernel" =>
            {[{source, "weight"}],
             fn [kernel] -> kernel |> Nx.transpose(axes: [2, 0, 1]) |> Nx.reverse(axes: [0]) end},
          "bias" => {[{source, "bias"}], fn [bias] -> bias end}
        }
      end

      %{
        "quantizer.semantic.codebooks.{n}" =>
          codebook.("decoder.quantizer.rvq_first.vq.layers.{n}._codebook"),
        "quantizer.semantic.output_projection" => "decoder.quantizer.rvq_first.output_proj",
        "quantizer.acoustic.codebooks.{n}" =>
          codebook.("decoder.quantizer.rvq_rest.vq.layers.{n}._codebook"),
        "quantizer.acoustic.output_projection" => "decoder.quantizer.rvq_rest.output_proj",
        "pre_conv" => "decoder.pre_conv.conv",
        "transformer.input_projection" => "decoder.pre_transformer.input_proj",
        "transformer.blocks.{n}.self_attention_norm" =>
          "decoder.pre_transformer.layers.{n}.input_layernorm",
        "transformer.blocks.{n}.self_attention.query" =>
          "decoder.pre_transformer.layers.{n}.self_attn.q_proj",
        "transformer.blocks.{n}.self_attention.key" =>
          "decoder.pre_transformer.layers.{n}.self_attn.k_proj",
        "transformer.blocks.{n}.self_attention.value" =>
          "decoder.pre_transformer.layers.{n}.self_attn.v_proj",
        "transformer.blocks.{n}.self_attention.output" =>
          "decoder.pre_transformer.layers.{n}.self_attn.o_proj",
        "transformer.blocks.{n}.self_attention_scale" =>
          "decoder.pre_transformer.layers.{n}.self_attn_layer_scale",
        "transformer.blocks.{n}.output_norm" =>
          "decoder.pre_transformer.layers.{n}.post_attention_layernorm",
        "transformer.blocks.{n}.ffn.gate" => "decoder.pre_transformer.layers.{n}.mlp.gate_proj",
        "transformer.blocks.{n}.ffn.intermediate" =>
          "decoder.pre_transformer.layers.{n}.mlp.up_proj",
        "transformer.blocks.{n}.ffn.output" => "decoder.pre_transformer.layers.{n}.mlp.down_proj",
        "transformer.blocks.{n}.ffn_scale" =>
          "decoder.pre_transformer.layers.{n}.mlp_layer_scale",
        "transformer.output_norm" => "decoder.pre_transformer.norm",
        "transformer.output_projection" => "decoder.pre_transformer.output_proj",
        "upsample.{n}.convnext.depthwise_conv" => "decoder.upsample.{n}.1.dwconv.conv",
        "upsample.{n}.convnext.norm" => "decoder.upsample.{n}.1.norm",
        "upsample.{n}.convnext.intermediate" => "decoder.upsample.{n}.1.pwconv1",
        "upsample.{n}.convnext.output" => "decoder.upsample.{n}.1.pwconv2",
        "upsample.{n}.convnext.scale" => %{
          "scale" => {[{"decoder.upsample.{n}.1", "gamma"}], fn [gamma] -> gamma end}
        },
        "vocoder.input_conv" => "decoder.decoder.0.conv",
        "vocoder.output_activation" => "decoder.decoder.#{num_blocks + 1}",
        "vocoder.output_conv" => "decoder.decoder.#{num_blocks + 2}.conv"
      }
      |> Map.merge(
        Map.new(0..(num_upsampling - 1), fn index ->
          {"upsample.#{index}.conv", conv_transpose.("decoder.upsample.#{index}.0.conv")}
        end)
      )
      |> Map.merge(
        Map.new(0..(num_blocks - 1), fn index ->
          {"vocoder.blocks.#{index}.conv",
           conv_transpose.("decoder.decoder.#{index + 1}.block.1.conv")}
        end)
      )
      |> Map.merge(vocoder_blocks_mapping(num_blocks))
    end

    defp vocoder_blocks_mapping(num_blocks) do
      for index <- 0..(num_blocks - 1), reduce: %{} do
        mapping ->
          source = "decoder.decoder.#{index + 1}.block"
          target = "vocoder.blocks.#{index}"

          units =
            Map.new(
              for unit <- 0..2,
                  {target_name, source_name} <- [
                    {"activation_1", "act1"},
                    {"conv_1", "conv1.conv"},
                    {"activation_2", "act2"},
                    {"conv_2", "conv2.conv"}
                  ] do
                {"#{target}.residual_units.#{unit}.#{target_name}",
                 "#{source}.#{unit + 2}.#{source_name}"}
              end
            )

          mapping
          |> Map.put("#{target}.activation", "#{source}.0")
          |> Map.merge(units)
      end
    end
  end
end
