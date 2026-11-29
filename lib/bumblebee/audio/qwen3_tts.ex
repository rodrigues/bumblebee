defmodule Bumblebee.Audio.Qwen3TTS do
  alias Bumblebee.Shared

  options =
    [
      vocab_size: [
        default: 3072,
        doc: """
        the number of distinct codes the talker reads and predicts for the first codebook,
        including its special codes
        """
      ],
      text_vocab_size: [
        default: 151_936,
        doc: "the vocabulary size of the text token embedding"
      ],
      text_hidden_size: [
        default: 2048,
        doc: "the dimensionality of the text token embedding, before its projection"
      ],
      max_positions: [
        default: 32_768,
        doc: "the maximum sequence length that the talker can process"
      ],
      hidden_size: [
        default: 2048,
        doc: "the dimensionality of the talker hidden layers"
      ],
      intermediate_size: [
        default: 6144,
        doc: "the dimensionality of the talker intermediate layers"
      ],
      attention_head_size: [
        default: 128,
        doc: "the size of the key, value, and query projection per attention head"
      ],
      num_blocks: [
        default: 28,
        doc: "the number of Transformer blocks in the talker"
      ],
      num_attention_heads: [
        default: 16,
        doc: "the number of attention heads for each attention layer in the talker"
      ],
      num_key_value_heads: [
        default: 8,
        doc: "the number of key value heads for each attention layer in the talker"
      ],
      activation: [
        default: :silu,
        doc: "the activation function"
      ],
      rotary_embedding_base: [
        default: 1_000_000,
        doc: "base for computing rotary embedding frequency in the talker"
      ],
      layer_norm_epsilon: [
        default: 1.0e-6,
        doc: "the epsilon used by RMS normalization layers"
      ],
      num_code_groups: [
        default: 16,
        doc: "the number of codebooks, which is the number of codes in each frame"
      ],
      code_predictor_vocab_size: [
        default: 2048,
        doc: "the number of codes in each codebook after the first"
      ],
      code_predictor_hidden_size: [
        default: 1024,
        doc: "the dimensionality of the code predictor hidden layers"
      ],
      code_predictor_intermediate_size: [
        default: 3072,
        doc: "the dimensionality of the code predictor intermediate layers"
      ],
      code_predictor_attention_head_size: [
        default: 128,
        doc: "the size of the key, value, and query projection per attention head"
      ],
      code_predictor_num_blocks: [
        default: 5,
        doc: "the number of Transformer blocks in the code predictor"
      ],
      code_predictor_num_attention_heads: [
        default: 16,
        doc: "the number of attention heads for each attention layer in the code predictor"
      ],
      code_predictor_num_key_value_heads: [
        default: 8,
        doc: "the number of key value heads for each attention layer in the code predictor"
      ],
      code_predictor_rotary_embedding_base: [
        default: 1_000_000,
        doc: "base for computing rotary embedding frequency in the code predictor"
      ],
      code_predictor_rotary_embedding_scaling_strategy: [
        default: nil,
        doc: """
        scaling configuration for rotary embedding in the code predictor, with the same values
        as `:rotary_embedding_scaling_strategy`
        """
      ],
      codec_pad_token_id: [default: 2148, doc: "the code padding the codec stream"],
      codec_bos_token_id: [default: 2149, doc: "the code that starts the speech"],
      codec_eos_token_id: [default: 2150, doc: "the code that ends the speech"],
      codec_think_token_id: [default: 2154, doc: "the code that precedes a chosen language"],
      codec_no_think_token_id: [default: 2155, doc: "the code used when no language is chosen"],
      codec_think_bos_token_id: [default: 2156, doc: "the code that opens the language"],
      codec_think_eos_token_id: [default: 2157, doc: "the code that closes the language"],
      codec_language_ids: [
        default: %{},
        doc: "a map from a language name, such as `\"portuguese\"`, to its code"
      ],
      speaker_encoder_mel_bins: [
        default: 128,
        doc: "the number of mel bands the speaker encoder reads in each frame"
      ],
      speaker_encoder_hidden_sizes: [
        default: [512, 512, 512, 512, 1536],
        doc: """
        the channels of the speaker encoder's blocks: the first convolution, each
        squeeze-and-excitation block, then the convolution that aggregates them
        """
      ],
      speaker_encoder_kernel_sizes: [
        default: [5, 3, 3, 3, 1],
        doc: "the kernel size of each block of the speaker encoder"
      ],
      speaker_encoder_dilations: [
        default: [1, 2, 3, 4, 1],
        doc: "the dilation of each block of the speaker encoder"
      ],
      speaker_encoder_attention_size: [
        default: 128,
        doc: "the dimensionality of the attention in the speaker encoder's pooling"
      ],
      speaker_encoder_res2net_scale: [
        default: 8,
        doc: "the number of channel groups in each Res2Net block of the speaker encoder"
      ],
      speaker_encoder_squeeze_excitation_size: [
        default: 128,
        doc: "the dimensionality of the squeeze-and-excitation bottleneck"
      ],
      speaker_embedding_size: [
        default: 1024,
        doc: """
        the dimensionality of the speaker embedding, which is the talker's hidden size
        in checkpoints that clone voices
        """
      ],
      tts_pad_token_id: [default: 151_671, doc: "the text token padding the text stream"],
      tts_bos_token_id: [default: 151_672, doc: "the text token that starts the text"],
      tts_eos_token_id: [default: 151_673, doc: "the text token that ends the text"]
    ] ++ Shared.common_options([:rotary_embedding_scaling_strategy])

  @moduledoc """
  Qwen3-TTS, which speaks text as frames of audio codes.

  The talker reads text tokens and the codes generated so far and
  predicts the first code of the next frame. The code predictor then
  predicts the remaining codes of the frame, one codebook at a time.
  `Bumblebee.Audio.Qwen3TTSTokenizer` turns the frames into a waveform.

  ## Architectures

    * `:for_speech_generation` - the talker, with a head predicting
      the first code of the next frame

    * `:code_predictor` - the code predictor, with one head for each
      codebook after the first

    * `:speaker_encoder` - the speaker encoder of checkpoints that clone
      voices, which turns a recording's mel spectrogram, from
      `Bumblebee.Audio.Qwen3TTSFeaturizer`, into a speaker embedding

  ## Inputs

  ### `:for_speech_generation`

    * `"text_ids"` - `{batch_size, sequence_length}`

      The text token at each position. Every position has one: the
      prompt's tokens, then the text padding token while speaking.

    * `"codec_ids"` - `{batch_size, sequence_length, num_code_groups}`

      The codes added to each position, one for each codebook, or -1
      where a codebook adds none. The prompt adds only special codes
      to the first codebook; each generated frame adds all its codes.

    * `"speaker_embedding"` - `{batch_size, hidden_size}`

      A speaker embedding from the `:speaker_encoder`, for cloning a
      voice. Optional.

    * `"speaker_mask"` - `{batch_size, sequence_length}`

      1 at the positions where the speaker embedding is added, which is
      where the prompt names the speaker. Required with
      `"speaker_embedding"`.

    * `"attention_mask"` - `{batch_size, sequence_length}`

      Mask indicating which positions to attend to.

    * `"position_ids"` - `{batch_size, sequence_length}`

      The position of each input in the sequence.

    * `"cache"`

      A container with cached layer results used to speed up sequential
      decoding, initialized with `Bumblebee.Text.Generation.init_cache/4`.

  ### `:code_predictor`

    * `"hidden_state"` - `{batch_size, hidden_size}`

      The talker's last hidden state, at the position that predicted
      the frame's first code.

    * `"codec_ids"` - `{batch_size, length}`

      The codes of the frame so far, from the first codebook, with
      `length` at most `num_code_groups - 1`.

  ### `:speaker_encoder`

    * `"input_features"` - `{batch_size, num_frames, speaker_encoder_mel_bins}`

      The log mel spectrogram of a recording.

  ## Outputs

  The talker returns `"logits"` for the first code of the next frame
  and its last `"hidden_state"`, which the code predictor reads. The
  code predictor returns `"logits"` of shape `{batch_size, length,
  code_predictor_vocab_size}`, where the logits at index `i` predict
  the code of codebook `i + 1`. The speaker encoder returns
  `"speaker_embedding"` of shape `{batch_size, speaker_embedding_size}`.

  ## Configuration

  #{Shared.options_doc(options)}
  """

  defstruct [architecture: :for_speech_generation] ++ Shared.option_defaults(options)

  @behaviour Bumblebee.ModelSpec
  @behaviour Bumblebee.Configurable
  @behaviour Bumblebee.Text.Generation

  import Bumblebee.Utils.Model, only: [join: 2]

  alias Bumblebee.Layers

  @impl true
  def architectures(), do: [:for_speech_generation, :code_predictor, :speaker_encoder]

  @impl true
  def config(spec, opts) do
    Shared.put_config_attrs(spec, opts)
  end

  @impl true
  def input_template(%__MODULE__{architecture: :for_speech_generation} = spec) do
    %{
      "text_ids" => Nx.template({1, 1}, :s64),
      "codec_ids" => Nx.template({1, 1, spec.num_code_groups}, :s64)
    }
  end

  def input_template(%__MODULE__{architecture: :code_predictor} = spec) do
    %{
      "hidden_state" => Nx.template({1, spec.hidden_size}, :f32),
      "codec_ids" => Nx.template({1, 1}, :s64)
    }
  end

  def input_template(%__MODULE__{architecture: :speaker_encoder} = spec) do
    %{"input_features" => Nx.template({1, 16, spec.speaker_encoder_mel_bins}, :f32)}
  end

  @impl true
  def init_cache(spec, batch_size, max_length, _inputs) do
    Layers.Decoder.init_cache(batch_size, max_length,
      hidden_size: spec.hidden_size,
      attention_head_size: spec.attention_head_size,
      decoder_num_attention_heads: spec.num_attention_heads,
      decoder_num_key_value_heads: spec.num_key_value_heads,
      decoder_num_blocks: spec.num_blocks
    )
  end

  @impl true
  def model(%__MODULE__{architecture: :for_speech_generation} = spec) do
    inputs =
      Bumblebee.Utils.Model.inputs_to_map([
        Axon.input("text_ids", shape: {nil, nil}),
        Axon.input("codec_ids", shape: {nil, nil, spec.num_code_groups}),
        Axon.input("speaker_embedding", optional: true, shape: {nil, spec.hidden_size}),
        Axon.input("speaker_mask", optional: true, shape: {nil, nil}),
        Axon.input("attention_mask", optional: true, shape: {nil, nil}),
        Axon.input("position_ids", optional: true, shape: {nil, nil}),
        Axon.input("cache", optional: true)
      ])

    text_embeddings =
      inputs["text_ids"]
      |> Axon.embedding(spec.text_vocab_size, spec.text_hidden_size,
        name: "embedder.text_embedding"
      )
      |> text_projection(spec, name: "embedder.text_projection")

    codec_embeddings =
      codec_embedding(inputs["codec_ids"], spec, name: "embedder.codec_embedding")

    embeddings = Axon.add(text_embeddings, codec_embeddings)

    embeddings =
      Layers.if_present inputs["speaker_embedding"] do
        Axon.layer(
          fn embeddings, speaker_embedding, speaker_mask, _opts ->
            type = Nx.type(embeddings)
            mask = speaker_mask |> Nx.new_axis(-1) |> Nx.as_type(type)
            speaker_embedding = speaker_embedding |> Nx.as_type(type) |> Nx.new_axis(1)
            Nx.add(embeddings, Nx.multiply(mask, speaker_embedding))
          end,
          [embeddings, inputs["speaker_embedding"], inputs["speaker_mask"]]
        )
      else
        embeddings
      end

    position_ids =
      Layers.default inputs["position_ids"] do
        Layers.default_position_ids(embeddings)
      end

    outputs =
      decoder(embeddings, position_ids, inputs["attention_mask"], inputs["cache"], talker(spec),
        name: "decoder"
      )

    hidden_state =
      Layers.rms_norm(outputs.hidden_state,
        epsilon: spec.layer_norm_epsilon,
        name: "output_norm"
      )

    logits = Axon.dense(hidden_state, spec.vocab_size, use_bias: false, name: "codec_head")

    Layers.output(%{
      logits: logits,
      hidden_state: hidden_state,
      hidden_states: Layers.append(outputs.hidden_states, hidden_state),
      attentions: outputs.attentions,
      cache: outputs.cache
    })
  end

  def model(%__MODULE__{architecture: :code_predictor} = spec) do
    talker_hidden_state = Axon.input("hidden_state", shape: {nil, spec.hidden_size})
    codec_ids = Axon.input("codec_ids", shape: {nil, nil})

    embeddings =
      Axon.concatenate(
        [
          Axon.nx(talker_hidden_state, &Nx.new_axis(&1, 1)),
          frame_embedding(codec_ids, spec, name: "embedder.codec_embedding")
        ],
        axis: 1
      )

    embeddings =
      if spec.code_predictor_hidden_size == spec.hidden_size do
        embeddings
      else
        Axon.dense(embeddings, spec.code_predictor_hidden_size, name: "embedder.projection")
      end

    outputs =
      decoder(
        embeddings,
        Layers.default_position_ids(embeddings),
        Layers.none(),
        Layers.none(),
        code_predictor(spec),
        name: "decoder"
      )

    hidden_state =
      Layers.rms_norm(outputs.hidden_state,
        epsilon: spec.layer_norm_epsilon,
        name: "output_norm"
      )

    Layers.output(%{logits: codebook_heads(hidden_state, spec, name: "codebook_heads")})
  end

  def model(%__MODULE__{architecture: :speaker_encoder} = spec) do
    input_features =
      Axon.input("input_features", shape: {nil, nil, spec.speaker_encoder_mel_bins})

    [first_size | sizes] = spec.speaker_encoder_hidden_sizes
    [first_kernel | kernels] = spec.speaker_encoder_kernel_sizes
    [first_dilation | dilations] = spec.speaker_encoder_dilations
    {block_sizes, [aggregate_size]} = Enum.split(sizes, -1)
    {block_kernels, [aggregate_kernel]} = Enum.split(kernels, -1)
    {block_dilations, [aggregate_dilation]} = Enum.split(dilations, -1)

    first =
      time_delay(input_features, first_size, first_kernel, first_dilation,
        name: "speaker_encoder.blocks.0"
      )

    {_, outputs} =
      [block_sizes, block_kernels, block_dilations]
      |> Enum.zip()
      |> Enum.with_index(1)
      |> Enum.reduce({first, []}, fn {{size, kernel, dilation}, index}, {hidden_state, outputs} ->
        hidden_state =
          squeeze_excitation_res2net(hidden_state, size, kernel, dilation, spec,
            name: "speaker_encoder.blocks.#{index}"
          )

        {hidden_state, [hidden_state | outputs]}
      end)

    speaker_embedding =
      outputs
      |> Enum.reverse()
      |> Axon.concatenate(axis: -1)
      |> time_delay(aggregate_size, aggregate_kernel, aggregate_dilation,
        name: "speaker_encoder.aggregation"
      )
      |> attentive_statistics_pooling(spec, name: "speaker_encoder.pooling")
      |> Axon.dense(spec.speaker_embedding_size, name: "speaker_encoder.output")

    Layers.output(%{speaker_embedding: speaker_embedding})
  end

  # A convolution padded to keep the length, by reflecting the signal at both ends, then ReLU
  defp time_delay(hidden_state, units, kernel_size, dilation, opts) do
    total = (kernel_size - 1) * dilation
    left = div(total, 2)

    hidden_state
    |> Axon.nx(&reflect_pad(&1, left, total - left))
    |> Axon.conv(units,
      kernel_size: kernel_size,
      kernel_dilation: dilation,
      padding: :valid,
      channels: :last,
      name: join(opts[:name], "conv")
    )
    |> Axon.relu()
  end

  defp reflect_pad(tensor, 0, 0), do: tensor

  defp reflect_pad(tensor, left, right) do
    length = Nx.axis_size(tensor, 1)
    before = tensor |> Nx.slice_along_axis(1, left, axis: 1) |> Nx.reverse(axes: [1])

    after_ =
      tensor |> Nx.slice_along_axis(length - right - 1, right, axis: 1) |> Nx.reverse(axes: [1])

    Nx.concatenate([before, tensor, after_], axis: 1)
  end

  defp squeeze_excitation_res2net(hidden_state, units, kernel_size, dilation, spec, opts) do
    name = opts[:name]
    shortcut = hidden_state

    hidden_state
    |> time_delay(units, 1, 1, name: join(name, "tdnn1"))
    |> res2net(units, kernel_size, dilation, spec, name: join(name, "res2net_block"))
    |> time_delay(units, 1, 1, name: join(name, "tdnn2"))
    |> squeeze_excitation(units, spec, name: join(name, "se_block"))
    |> Axon.add(shortcut)
  end

  # The channels in groups: the first passes through, and each following one goes through a
  # convolution after adding the previous group's output
  defp res2net(hidden_state, units, kernel_size, dilation, spec, opts) do
    scale = spec.speaker_encoder_res2net_scale
    group_size = div(units, scale)

    groups =
      for index <- 0..(scale - 1) do
        Axon.nx(hidden_state, &Nx.slice_along_axis(&1, index * group_size, group_size, axis: -1))
      end

    [first | rest] = groups

    {outputs, _} =
      rest
      |> Enum.with_index()
      |> Enum.map_reduce(nil, fn {group, index}, previous ->
        input = if previous, do: Axon.add(group, previous), else: group

        output =
          time_delay(input, group_size, kernel_size, dilation,
            name: join(opts[:name], "blocks.#{index}")
          )

        {output, output}
      end)

    Axon.concatenate([first | outputs], axis: -1)
  end

  defp squeeze_excitation(hidden_state, units, spec, opts) do
    name = opts[:name]

    scale =
      hidden_state
      |> Axon.nx(&Nx.mean(&1, axes: [1], keep_axes: true))
      |> Axon.conv(spec.speaker_encoder_squeeze_excitation_size,
        kernel_size: 1,
        channels: :last,
        name: join(name, "conv1")
      )
      |> Axon.relu()
      |> Axon.conv(units, kernel_size: 1, channels: :last, name: join(name, "conv2"))
      |> Axon.sigmoid()

    Axon.multiply(hidden_state, scale)
  end

  # The mean and standard deviation of each channel over time, weighted by an attention that
  # sees each frame next to the unweighted mean and standard deviation
  defp attentive_statistics_pooling(hidden_state, spec, opts) do
    name = opts[:name]
    channels = List.last(spec.speaker_encoder_hidden_sizes)

    context =
      Axon.nx(hidden_state, fn hidden_state ->
        length = Nx.axis_size(hidden_state, 1)
        weights = Nx.broadcast(1 / length, {1, length, 1})
        {mean, std} = weighted_statistics(hidden_state, weights)
        shape = Nx.shape(hidden_state)

        Nx.concatenate(
          [
            hidden_state,
            Nx.broadcast(Nx.new_axis(mean, 1), shape),
            Nx.broadcast(Nx.new_axis(std, 1), shape)
          ],
          axis: -1
        )
      end)

    attention =
      context
      |> time_delay(spec.speaker_encoder_attention_size, 1, 1, name: join(name, "tdnn"))
      |> Axon.tanh()
      |> Axon.conv(channels, kernel_size: 1, channels: :last, name: join(name, "conv"))
      |> Axon.nx(&Axon.Activations.softmax(&1, axis: 1))

    Axon.layer(
      fn hidden_state, attention, _opts ->
        {mean, std} = weighted_statistics(hidden_state, attention)
        Nx.concatenate([mean, std], axis: -1)
      end,
      [hidden_state, attention]
    )
  end

  defp weighted_statistics(hidden_state, weights) do
    mean = Nx.sum(Nx.multiply(weights, hidden_state), axes: [1])
    deviation = Nx.subtract(hidden_state, Nx.new_axis(mean, 1))
    variance = Nx.sum(Nx.multiply(weights, Nx.multiply(deviation, deviation)), axes: [1])
    {mean, Nx.sqrt(Nx.max(variance, 1.0e-12))}
  end

  defp talker(spec) do
    %{
      hidden_size: spec.hidden_size,
      intermediate_size: spec.intermediate_size,
      attention_head_size: spec.attention_head_size,
      num_blocks: spec.num_blocks,
      num_attention_heads: spec.num_attention_heads,
      num_key_value_heads: spec.num_key_value_heads,
      rotary_embedding_base: spec.rotary_embedding_base,
      rotary_embedding_scaling_strategy: spec.rotary_embedding_scaling_strategy,
      max_positions: spec.max_positions,
      activation: spec.activation,
      layer_norm_epsilon: spec.layer_norm_epsilon
    }
  end

  defp code_predictor(spec) do
    %{
      hidden_size: spec.code_predictor_hidden_size,
      intermediate_size: spec.code_predictor_intermediate_size,
      attention_head_size: spec.code_predictor_attention_head_size,
      num_blocks: spec.code_predictor_num_blocks,
      num_attention_heads: spec.code_predictor_num_attention_heads,
      num_key_value_heads: spec.code_predictor_num_key_value_heads,
      rotary_embedding_base: spec.code_predictor_rotary_embedding_base,
      rotary_embedding_scaling_strategy: spec.code_predictor_rotary_embedding_scaling_strategy,
      max_positions: spec.num_code_groups,
      activation: spec.activation,
      layer_norm_epsilon: spec.layer_norm_epsilon
    }
  end

  defp text_projection(embeddings, spec, opts) do
    name = opts[:name]

    embeddings
    |> Axon.dense(spec.text_hidden_size, name: join(name, "intermediate"))
    |> Layers.activation(spec.activation)
    |> Axon.dense(spec.hidden_size, name: join(name, "output"))
  end

  # The first codebook has the talker's table, which also holds the special codes; each
  # following codebook has its own table, kept with the code predictor
  defp codebook_tables(spec) do
    first = Axon.param("kernel", {spec.vocab_size, spec.hidden_size})

    rest =
      Axon.param(
        "code_predictor_kernel",
        {spec.num_code_groups - 1, spec.code_predictor_vocab_size, spec.hidden_size}
      )

    {first, rest}
  end

  defp codec_embedding(codec_ids, spec, opts) do
    {first, rest} = codebook_tables(spec)

    Axon.layer(&codec_embedding_impl/4, [codec_ids, first, rest],
      name: opts[:name],
      op_name: :codec_embedding
    )
  end

  defp codec_embedding_impl(codec_ids, first, rest, _opts) do
    {_, _, num_code_groups} = Nx.shape(codec_ids)
    first_ids = codec_ids[[.., .., 0]]

    first_embeddings =
      Nx.take(first, Nx.max(first_ids, 0), axis: 0)
      |> Nx.multiply(Nx.new_axis(Nx.greater_equal(first_ids, 0), -1))

    rest_ids = codec_ids[[.., .., 1..(num_code_groups - 1)//1]]
    {num_tables, table_size, hidden_size} = Nx.shape(rest)
    offsets = Nx.iota({1, 1, num_tables}) |> Nx.multiply(table_size)

    rest_embeddings =
      rest
      |> Nx.reshape({num_tables * table_size, hidden_size})
      |> Nx.take(Nx.add(Nx.max(rest_ids, 0), offsets), axis: 0)
      |> Nx.multiply(Nx.new_axis(Nx.greater_equal(rest_ids, 0), -1))
      |> Nx.sum(axes: [2])

    Nx.add(first_embeddings, rest_embeddings)
  end

  # The embedding of each code of a frame, in the table of its codebook
  defp frame_embedding(codec_ids, spec, opts) do
    {first, rest} = codebook_tables(spec)

    Axon.layer(&frame_embedding_impl/4, [codec_ids, first, rest],
      name: opts[:name],
      op_name: :frame_embedding
    )
  end

  defp frame_embedding_impl(codec_ids, first, rest, _opts) do
    {_, length} = Nx.shape(codec_ids)
    first_embeddings = Nx.take(first, codec_ids[[.., 0..0]], axis: 0)

    if length == 1 do
      first_embeddings
    else
      {num_tables, table_size, hidden_size} = Nx.shape(rest)
      offsets = Nx.iota({1, length - 1}) |> Nx.multiply(table_size)

      rest_embeddings =
        rest
        |> Nx.reshape({num_tables * table_size, hidden_size})
        |> Nx.take(Nx.add(codec_ids[[.., 1..-1//1]], offsets), axis: 0)

      Nx.concatenate([first_embeddings, rest_embeddings], axis: 1)
    end
  end

  # The output at position i + 1 goes through the head of codebook i + 1
  defp codebook_heads(hidden_state, spec, opts) do
    kernel =
      Axon.param(
        "kernel",
        {spec.num_code_groups - 1, spec.code_predictor_hidden_size,
         spec.code_predictor_vocab_size}
      )

    Axon.layer(
      fn hidden_state, kernel, _opts ->
        {_, positions, _} = Nx.shape(hidden_state)
        length = positions - 1
        hidden_state = Nx.transpose(hidden_state[[.., 1..length//1]], axes: [1, 0, 2])
        kernel = kernel[0..(length - 1)//1]
        Nx.dot(hidden_state, [2], [0], kernel, [1], [0]) |> Nx.transpose(axes: [1, 0, 2])
      end,
      [hidden_state, kernel],
      name: opts[:name],
      op_name: :codebook_heads
    )
  end

  defp decoder(hidden_state, position_ids, attention_mask, cache, dims, opts) do
    name = opts[:name]

    qk_norm = &Layers.rms_norm(&1, epsilon: dims.layer_norm_epsilon, channel_index: -1, name: &2)

    Layers.Transformer.blocks(
      hidden_state,
      [
        num_blocks: dims.num_blocks,
        attention_mask: attention_mask,
        cache: cache,
        name: join(name, "blocks")
      ],
      fn hidden_state, block ->
        name = block.name
        shortcut = hidden_state

        {hidden_state, attention, self_attention_cache} =
          hidden_state
          |> Layers.rms_norm(
            epsilon: dims.layer_norm_epsilon,
            name: join(name, "self_attention_norm")
          )
          |> Layers.Transformer.self_attention(block,
            num_heads: dims.num_attention_heads,
            num_key_value_heads: dims.num_key_value_heads,
            hidden_size: dims.hidden_size,
            attention_head_size: dims.attention_head_size,
            causal: true,
            query_norm: qk_norm,
            key_norm: qk_norm,
            rotary_embedding: [
              position_ids: position_ids,
              max_positions: dims.max_positions,
              base: dims.rotary_embedding_base,
              scaling_strategy: dims.rotary_embedding_scaling_strategy
            ],
            query_use_bias: false,
            key_use_bias: false,
            value_use_bias: false,
            output_use_bias: false,
            name: join(name, "self_attention")
          )

        hidden_state = Axon.add(hidden_state, shortcut)
        shortcut = hidden_state

        hidden_state =
          hidden_state
          |> Layers.rms_norm(epsilon: dims.layer_norm_epsilon, name: join(name, "output_norm"))
          |> Layers.Transformer.gated_ffn(dims.intermediate_size, dims.hidden_size,
            activation: dims.activation,
            name: join(name, "ffn")
          )
          |> Axon.add(shortcut)

        %{
          hidden_state: hidden_state,
          attention: attention,
          self_attention_cache: self_attention_cache
        }
      end
    )
  end

  defimpl Bumblebee.HuggingFace.Transformers.Config do
    # The talker's rotary embedding has three sections, for time, height and width, but
    # speech gives all three the same position, which makes it the plain rotary embedding
    def load(spec, data) do
      import Shared.Converters

      talker = Map.fetch!(data, "talker_config")
      predictor = Map.fetch!(talker, "code_predictor_config")

      opts =
        convert!(talker,
          vocab_size: {"vocab_size", number()},
          text_vocab_size: {"text_vocab_size", number()},
          text_hidden_size: {"text_hidden_size", number()},
          max_positions: {"max_position_embeddings", number()},
          hidden_size: {"hidden_size", number()},
          intermediate_size: {"intermediate_size", number()},
          attention_head_size: {"head_dim", number()},
          num_blocks: {"num_hidden_layers", number()},
          num_attention_heads: {"num_attention_heads", number()},
          num_key_value_heads: {"num_key_value_heads", number()},
          activation: {"hidden_act", activation()},
          layer_norm_epsilon: {"rms_norm_eps", number()},
          num_code_groups: {"num_code_groups", number()},
          codec_pad_token_id: {"codec_pad_id", number()},
          codec_bos_token_id: {"codec_bos_id", number()},
          codec_eos_token_id: {"codec_eos_token_id", number()},
          codec_think_token_id: {"codec_think_id", number()},
          codec_no_think_token_id: {"codec_nothink_id", number()},
          codec_think_bos_token_id: {"codec_think_bos_id", number()},
          codec_think_eos_token_id: {"codec_think_eos_id", number()},
          codec_language_ids: {"codec_language_id", map(string(), number())}
        ) ++
          convert!(predictor,
            code_predictor_vocab_size: {"vocab_size", number()},
            code_predictor_hidden_size: {"hidden_size", number()},
            code_predictor_intermediate_size: {"intermediate_size", number()},
            code_predictor_attention_head_size: {"head_dim", number()},
            code_predictor_num_blocks: {"num_hidden_layers", number()},
            code_predictor_num_attention_heads: {"num_attention_heads", number()},
            code_predictor_num_key_value_heads: {"num_key_value_heads", number()}
          ) ++
          Shared.rotary_embedding_options_from_transformers(talker) ++
          for {key, value} <- Shared.rotary_embedding_options_from_transformers(predictor) do
            {:"code_predictor_#{key}", value}
          end ++
          convert!(Map.get(data, "speaker_encoder_config", %{}),
            speaker_encoder_mel_bins: {"mel_dim", number()},
            speaker_encoder_hidden_sizes: {"enc_channels", list(number())},
            speaker_encoder_kernel_sizes: {"enc_kernel_sizes", list(number())},
            speaker_encoder_dilations: {"enc_dilations", list(number())},
            speaker_encoder_attention_size: {"enc_attention_channels", number()},
            speaker_encoder_res2net_scale: {"enc_res2net_scale", number()},
            speaker_encoder_squeeze_excitation_size: {"enc_se_channels", number()},
            speaker_embedding_size: {"enc_dim", number()}
          ) ++
          convert!(data,
            tts_pad_token_id: {"tts_pad_token_id", number()},
            tts_bos_token_id: {"tts_bos_token_id", number()},
            tts_eos_token_id: {"tts_eos_token_id", number()}
          )

      @for.config(spec, opts)
    end
  end

  defimpl Bumblebee.HuggingFace.Transformers.Model do
    def params_mapping(spec) do
      tables =
        for index <- 0..(spec.num_code_groups - 2) do
          {"talker.code_predictor.model.codec_embedding.#{index}", "weight"}
        end

      codec_embedding = %{
        "kernel" => {[{"talker.model.codec_embedding", "weight"}], fn [table] -> table end},
        "code_predictor_kernel" => {tables, &Nx.stack/1}
      }

      blocks = fn prefix ->
        %{
          "decoder.blocks.{n}.self_attention.query" => "#{prefix}.layers.{n}.self_attn.q_proj",
          "decoder.blocks.{n}.self_attention.key" => "#{prefix}.layers.{n}.self_attn.k_proj",
          "decoder.blocks.{n}.self_attention.value" => "#{prefix}.layers.{n}.self_attn.v_proj",
          "decoder.blocks.{n}.self_attention.output" => "#{prefix}.layers.{n}.self_attn.o_proj",
          "decoder.blocks.{n}.self_attention.query_norm" =>
            "#{prefix}.layers.{n}.self_attn.q_norm",
          "decoder.blocks.{n}.self_attention.key_norm" => "#{prefix}.layers.{n}.self_attn.k_norm",
          "decoder.blocks.{n}.self_attention_norm" => "#{prefix}.layers.{n}.input_layernorm",
          "decoder.blocks.{n}.ffn.gate" => "#{prefix}.layers.{n}.mlp.gate_proj",
          "decoder.blocks.{n}.ffn.intermediate" => "#{prefix}.layers.{n}.mlp.up_proj",
          "decoder.blocks.{n}.ffn.output" => "#{prefix}.layers.{n}.mlp.down_proj",
          "decoder.blocks.{n}.output_norm" => "#{prefix}.layers.{n}.post_attention_layernorm",
          "output_norm" => "#{prefix}.norm"
        }
      end

      case spec.architecture do
        :speaker_encoder ->
          num_blocks = length(spec.speaker_encoder_hidden_sizes) - 2

          blocks =
            for index <- 1..num_blocks//1,
                {target, source} <- [
                  {"tdnn1.conv", "tdnn1.conv"},
                  {"tdnn2.conv", "tdnn2.conv"},
                  {"se_block.conv1", "se_block.conv1"},
                  {"se_block.conv2", "se_block.conv2"},
                  {"res2net_block.blocks.{m}.conv", "res2net_block.blocks.{m}.conv"}
                ],
                into: %{} do
              {"speaker_encoder.blocks.#{index}.#{target}",
               "speaker_encoder.blocks.#{index}.#{source}"}
            end

          Map.merge(blocks, %{
            "speaker_encoder.blocks.0.conv" => "speaker_encoder.blocks.0.conv",
            "speaker_encoder.aggregation.conv" => "speaker_encoder.mfa.conv",
            "speaker_encoder.pooling.tdnn.conv" => "speaker_encoder.asp.tdnn.conv",
            "speaker_encoder.pooling.conv" => "speaker_encoder.asp.conv",
            "speaker_encoder.output" => %{
              "kernel" =>
                {[{"speaker_encoder.fc", "weight"}],
                 fn [kernel] -> kernel |> Nx.squeeze(axes: [2]) |> Nx.transpose() end},
              "bias" => {[{"speaker_encoder.fc", "bias"}], fn [bias] -> bias end}
            }
          })

        :for_speech_generation ->
          Map.merge(blocks.("talker.model"), %{
            "embedder.text_embedding" => "talker.model.text_embedding",
            "embedder.text_projection.intermediate" => "talker.text_projection.linear_fc1",
            "embedder.text_projection.output" => "talker.text_projection.linear_fc2",
            "embedder.codec_embedding" => codec_embedding,
            "codec_head" => "talker.codec_head"
          })

        :code_predictor ->
          heads =
            for index <- 0..(spec.num_code_groups - 2) do
              {"talker.code_predictor.lm_head.#{index}", "weight"}
            end

          Map.merge(blocks.("talker.code_predictor.model"), %{
            "embedder.codec_embedding" => codec_embedding,
            "embedder.projection" => "talker.code_predictor.small_to_mtp_projection",
            "codebook_heads" => %{
              "kernel" =>
                {heads, fn heads -> heads |> Nx.stack() |> Nx.transpose(axes: [0, 2, 1]) end}
            }
          })
      end
    end
  end
end
