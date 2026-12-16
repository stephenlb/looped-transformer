/// Looped Transformer
/// Looped Transformer
/// Recurrent Looped Transformer
/// Huamn Brain = 100 Trillion 1000 Trillion
/// AI brain = 10 Trillion
/// Goal = Learning the ai stack for SOTA Models
/// Looped Transformer
/// Based on: https://yifanzhang-pro.github.io/recurrent-looped-tranformer/Recurrent_Looped_Transformer.pdf
/// Rust programming language
/// Candle Lib by Hugginface
///  Blum StephenGPT



/// TODO a forward pass on basic
/// TODO find a tokenizern - some other persons tokenizer
/// TODO how many params should it be????? 101m
/// TODO 
/// TODO 

use candle_core::{Tensor, Device, DType};
use candle_nn::{Embedding, Linear};
use candle_nn::{VarBuilder, VarMap, embedding, linear};

use tokenizers::tokenizer::{Result, Tokenizer};
//use anyhow::Result;

//Weights Bias <-> Parameters


///  Outline of 
///  "Hi stephen whats kernal" --> Tokens
///   0  1       2     3
///  embedding layer
///  0 [1,2,3,4,5]   Hi
///  1 [1,2,3,4,5] stephen
///  2 [1,2,3,4,5] whats
///  3 [1,2,3,4,5] kernal
///  positional encoding (rotary encoding)
///  Decoder/Encoder <----------------  
    ///  input layer                 |
    ///  Self Attention -> QKV O     | 3x
    ///  Output ----------------------
   //tokesn -> Q -> Matrix 2d Array
   // K -> Matrix 2d Array
   // V -> Matrix 2d Array
/// Output -> logits "next most likely word"
/// Softmax
/// Select token
/// "do"
/// 
/// 
/// 

struct Attention {
}

struct EncoderBlock {
    attention: Attention
}

// Loopped
struct DecoderBlock {
    attention: Attention,
}

struct FeedForward {
    linear1: Linear,
    linear2: Linear,
}

impl FeedForward {
    fn new(varbuilder: VarBuilder) -> Result<Self> {
        let linear1 = linear(1, 1, varbuilder.pp("linear1"))?;
        let linear2 = linear(1, 1, varbuilder.pp("linear1"))?;

        Ok(Self {
            linear1,
            linear2,
        })
    }

}

struct RecurrentLoopedTransfomer {
    embed: Embedding,
    ff: FeedForward,
}

impl RecurrentLoopedTransfomer {
    fn init(varbuilder: VarBuilder) -> Result<Self> {
        let embed = embedding(
            10, 10,
            varbuilder.pp("embedding")
        )?;
        let ff: FeedForward = FeedForward::new(varbuilder)?;

        Ok(Self {
            embed,
            ff,
        })
    }
}

fn main() -> Result<()> {
    let varmap = VarMap::new();
    let device = Device::Cpu;
    let varbuilder = VarBuilder::from_varmap(
        &varmap,
        DType::F32,
        &device,
    );
    let model = RecurrentLoopedTransfomer::init(varbuilder)?;
    let tk = Tokenizer::from_pretrained("bert-base-uncased", None)?;
    let encoding = tk.encode("Hello Wisfiy", true)?;
    //println!("Tokens: {:?}", encoding.get_tokens());
    //println!("IDs: {:?}", encoding.get_ids());
    //println!("Hello, world!");
    //let decoded = tk.decode(encoding.get_ids())?;
    //println!("Decoded: {}", decoded);
    Ok(())
}
