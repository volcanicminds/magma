class Magma < Formula
  desc "Runs mixture-of-experts models larger than the Mac's memory"
  homepage "https://github.com/volcanicminds/magma"
  url "https://github.com/volcanicminds/magma/archive/refs/tags/v0.1.5.tar.gz"
  sha256 "44340bd9b0238030be5d60bc30723831cec4773beab2edce7c9c5ddd01396321"
  license all_of: ["MIT", "Apache-2.0"]

  depends_on arch: :arm64
  depends_on macos: :sequoia

  def install
    system "make", "-C", "engine"
    bin.install "engine/build/magma"
    pkgshare.install "engine/kernels", "engine/text"
    prefix.install "LICENSE", "THIRD_PARTY_NOTICES.md"
  end

  def caveats
    <<~EOS
      Prepare a model, then start its server:
        magma setup
        magma serve

      To remove magma, use its own command: it deletes what it made in ~/.magma,
      asks before deleting a model it downloaded, then removes the program.
      brew uninstall magma alone leaves ~/.magma, tens of GB with a model:
        magma uninstall
    EOS
  end

  test do
    assert_match "usage: magma", shell_output("#{bin}/magma help serve")
    ENV["MAGMA_HOME"] = testpath/"home"
    # Not magma uninstall: it ends by running brew uninstall magma.
    assert_match "no models", shell_output("#{bin}/magma ls")
  end
end
