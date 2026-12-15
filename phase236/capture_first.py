# Cache this directory's first-service packer before trial153 modifies sys.path.
import inputs
from capture import main,pack
assert pack is inputs.pack
main(strict=True)
