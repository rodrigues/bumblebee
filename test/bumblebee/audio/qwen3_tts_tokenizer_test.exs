defmodule Bumblebee.Audio.Qwen3TTSTokenizerTest do
  use ExUnit.Case, async: true

  import Bumblebee.TestHelpers

  @moduletag model_test_tags()

  test ":decoder" do
    assert {:ok, %{model: model, params: params, spec: spec}} =
             Bumblebee.load_model({:hf, "bumblebee-testing/tiny-random-Qwen3TTSTokenizerV2Model"})

    assert %Bumblebee.Audio.Qwen3TTSTokenizer{architecture: :decoder} = spec

    inputs = %{
      "audio_codes" =>
        Nx.tensor([
          [
            [15, 19, 12, 22],
            [7, 15, 5, 19],
            [24, 28, 21, 9],
            [9, 19, 17, 3],
            [11, 19, 8, 2],
            [26, 16, 31, 0],
            [20, 10, 20, 19],
            [22, 20, 28, 18],
            [19, 16, 18, 22],
            [21, 6, 29, 18]
          ]
        ])
    }

    outputs = Axon.predict(model, params, inputs)

    # 10 frames, upsampled 2 times after the transformer and 2 and 3 times in the vocoder
    assert Nx.shape(outputs.waveform) == {1, 120}

    # Spans 12 frames' worth of samples, so a sliding window of 4 frames shows
    assert_all_close(
      outputs.waveform[[.., 0..-1//10]],
      Nx.tensor([
        [
          0.0003,
          -0.0018,
          0.0604,
          -0.0160,
          -0.0586,
          0.2380,
          -0.0213,
          0.0903,
          -0.0039,
          0.2331,
          -0.3166,
          0.1184
        ]
      ])
    )
  end

  test ":encoder" do
    assert {:ok, %{model: model, params: params, spec: spec}} =
             Bumblebee.load_model(
               {:hf, "bumblebee-testing/tiny-random-Qwen3TTSTokenizerV2Model"},
               architecture: :encoder
             )

    assert %Bumblebee.Audio.Qwen3TTSTokenizer{
             architecture: :encoder,
             encoder_downsampling_ratios: [2, 2, 3],
             encoder_downsample_kernel_size: 4
           } = spec

    # 221 samples, not a whole number of frames, and 19 positions for the transformer
    n = Nx.iota({1, 221}, type: :f32)

    waveform =
      Nx.add(
        Nx.multiply(0.5, Nx.sin(Nx.multiply(n, 0.37))),
        Nx.multiply(0.1, Nx.sin(Nx.multiply(n, 2.9)))
      )

    outputs = Axon.predict(model, params, %{"waveform" => waveform})

    assert Nx.to_list(outputs.audio_codes) == [
             [
               [31, 24, 15, 14],
               [31, 6, 29, 14],
               [31, 6, 13, 24],
               [31, 28, 10, 24],
               [31, 6, 15, 7],
               [31, 28, 10, 24],
               [31, 6, 29, 14],
               [31, 6, 18, 24],
               [31, 13, 29, 24],
               [31, 28, 29, 24]
             ]
           ]
  end
end
