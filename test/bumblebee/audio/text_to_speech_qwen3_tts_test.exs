defmodule Bumblebee.Audio.TextToSpeechQwen3TTSTest do
  use ExUnit.Case, async: false

  import Bumblebee.TestHelpers

  @moduletag serving_test_tags()

  test "speaks a text in a designed voice" do
    # Since we don't assert on the result in this case, we use
    # a tiny random checkpoint. This test is basically to verify
    # the whole generation computation end-to-end

    repo = {:hf, "bumblebee-testing/tiny-random-Qwen3TTSForConditionalGeneration"}

    {:ok, talker} = Bumblebee.load_model(repo)
    {:ok, code_predictor} = Bumblebee.load_model(repo, architecture: :code_predictor)

    {:ok, decoder} =
      Bumblebee.load_model({:hf, "bumblebee-testing/tiny-random-Qwen3TTSTokenizerV2Model"})

    {:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, "Qwen/Qwen3-0.6B"})
    {:ok, generation_config} = Bumblebee.load_generation_config(repo)
    generation_config = Bumblebee.configure(generation_config, max_new_tokens: 5)

    serving =
      Bumblebee.Audio.text_to_speech_qwen3_tts(
        talker,
        code_predictor,
        decoder,
        tokenizer,
        generation_config
      )

    assert %{audio: %Nx.Tensor{shape: {num_samples}}, sampling_rate: 24000} =
             Nx.Serving.run(serving, "Hello.")

    %{waveform: frame_waveform} =
      Axon.predict(decoder.model, decoder.params, %{"audio_codes" => Nx.broadcast(0, {1, 1, 4})})

    samples_per_frame = Nx.axis_size(frame_waveform, 1)
    assert num_samples in Enum.map(1..5, &(&1 * samples_per_frame))

    input = %{text: "Olá.", instruct: "A calm voice.", language: "portuguese", seed: 0}

    assert %{audio: %Nx.Tensor{shape: {_}}, sampling_rate: 24000} =
             Nx.Serving.run(serving, input)

    assert_raise ArgumentError, ~r/expected :language to be nil or one of/, fn ->
      Nx.Serving.run(serving, %{text: "Hello.", language: "klingon"})
    end

    # A batch, padded on the left to the longest prompt, as with :compile

    short = "Hi."
    long = %{text: "A much longer sentence to speak.", language: "english"}

    [short_result, long_result] = Nx.Serving.run(serving, [short, long])
    assert_all_close(short_result.audio, Nx.Serving.run(serving, short).audio)
    assert_all_close(long_result.audio, Nx.Serving.run(serving, long).audio)

    compiled_serving =
      Bumblebee.Audio.text_to_speech_qwen3_tts(
        talker,
        code_predictor,
        decoder,
        tokenizer,
        generation_config,
        compile: [batch_size: 2, sequence_length: 64]
      )

    assert_all_close(Nx.Serving.run(compiled_serving, short).audio, short_result.audio)

    # With sampling

    generation_config =
      Bumblebee.configure(generation_config,
        strategy: %{type: :multinomial_sampling, top_k: 5},
        temperature: 0.9
      )

    serving =
      Bumblebee.Audio.text_to_speech_qwen3_tts(
        talker,
        code_predictor,
        decoder,
        tokenizer,
        generation_config,
        defn_options: [compiler: EXLA]
      )

    input = %{text: "Hello.", seed: 0}
    assert Nx.Serving.run(serving, input) == Nx.Serving.run(serving, input)
  end
end
