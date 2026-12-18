{
  description = "Gufo with the Mistral 5 Nano extension";
  inputs.gufo.url = "github:gufo-org/gufo/b4ffa663343bc76d565d554a91a4985e8fe005e7";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self.outPath ];
    };
  };
}
