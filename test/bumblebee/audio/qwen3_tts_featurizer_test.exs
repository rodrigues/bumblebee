defmodule Bumblebee.Audio.Qwen3TTSFeaturizerTest do
  use ExUnit.Case, async: true

  import Bumblebee.TestHelpers

  test "the log mel spectrogram of a recording" do
    featurizer = Bumblebee.configure(Bumblebee.Audio.Qwen3TTSFeaturizer)

    # 0.3 s at 24 kHz: a rising tone and a quiet high one
    t = Nx.divide(Nx.iota({7200}, type: :f32), 24_000)
    phase = Nx.multiply(Nx.multiply(2 * :math.pi(), Nx.add(200, Nx.multiply(600, t))), t)
    high = Nx.sin(Nx.multiply(2 * :math.pi() * 3100, t))
    waveform = Nx.add(Nx.multiply(0.5, Nx.sin(phase)), Nx.multiply(0.05, high))

    %{"input_features" => features} = Bumblebee.apply_featurizer(featurizer, waveform)

    assert Nx.shape(features) == {1, 28, 128}

    assert_all_close(
      features[[0, 0..2, 0..3]],
      Nx.tensor([
        [-0.3400, -0.2834, -0.1737, -0.0148],
        [-2.1338, -2.0888, -2.0091, -1.8728],
        [-6.6473, -6.1032, -5.4452, -4.6489]
      ]),
      atol: 1.0e-3
    )

    assert_all_close(
      features[[0, -1, -4..-1//1]],
      Nx.tensor([-6.3476, -6.3626, -6.3690, -6.3750]),
      atol: 1.0e-3
    )

    assert_all_close(Nx.mean(features), Nx.tensor(-8.7709), atol: 1.0e-3)
  end
end
