/// Looped Transformer
/// Looped Transformer
/// Recurrent Looped Transformer
/// Human Brain = 100 Trillion 1000 Trillion
/// SOTA = State of the Art
/// Recurrent looped transofmer - 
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

use candle_core::{Tensor, Device, DType, D};
use candle_nn::{Embedding, Linear, Module, Sequential};
use candle_nn::{VarBuilder, VarMap, embedding, linear, seq};

use tokenizers::tokenizer::{Result, Tokenizer};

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

const INHIDDEN: usize = 32;
const INLATENT: usize = 16;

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
    sequence: Sequential,
}

impl FeedForward {
    fn new(varbuilder: VarBuilder) -> Result<Self> {
        let sequence = seq()
            .add(linear(INHIDDEN, INLATENT, varbuilder.pp("linear1"))?)
            .add_fn(|p| p.gelu())
            .add(linear(INLATENT, INHIDDEN, varbuilder.pp("linear2"))?);

        Ok(Self {
            sequence,
        })
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        Ok(self.sequence.forward(input)?)
    }
}

struct RecurrentLoopedTransfomer {
    tokenizer: Tokenizer,
    embed: Embedding,
    // TODO decoder block
    ff: FeedForward,
    device: Device,
}

impl RecurrentLoopedTransfomer {
    fn init(device: Device, varbuilder: VarBuilder) -> Result<Self> {
        let tokenizer = Tokenizer::from_pretrained("bert-base-uncased", None)?;
        let embed = embedding(
            tokenizer.get_vocab_size(true),
            INHIDDEN,
            varbuilder.pp("embedding")
        )?;
        let ff: FeedForward = FeedForward::new(varbuilder)?;

        Ok(Self {
            embed,
            ff,
            tokenizer,
            device,
        })

    }

    fn encode(&self, input: &[&str]) -> Result<Tensor> {
        let token_tensor = Tensor::new(&[1.0f32,2.0,3.0,4.0,5.0,6.0], &self.device)?;
        let encoding = self.tokenizer.encode(input, true)?;
        let ids = encoding.get_ids();
        let ids: Vec<u32> = ids.into();
        let tokens = Tensor::new(ids, &self.device)?;

        Ok(tokens)
    }

    fn decode(&self, input: &Tensor) -> Result<Vec<String>> {
        // Batch Token Logits
        let tokens: Tensor = input.argmax(D::Minus1)?;
        //let tokens: Vec<Vec<u32>> = tokens.to_vec2()?;
        //println!("Vec<Vec<u32>>: {:?}", tokens);
        println!("ARG MAX Yah!: {:?}", tokens);

        //let out: Vec<String> = tokens.iter().map(|v| self.tokenizer.decode(v.as_slice(), true).unwrap()).collect();
        //Ok(out)
        //let decoded = self.tokenizer.decode(tokens.as_slice(), true);
        //println!("Decoded: {}", decoded);
        Ok(["asdf".to_string()].to_vec())
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let embeddings = self.embed.forward(input)?;
        let out = self.ff.forward(&embeddings)?;
        Ok(out)
    }
}

fn main() -> Result<()> {
    let varmap = VarMap::new();
    let device = Device::Cpu;
    //let device = Device::metal_if_avaiable();
    let varbuilder = VarBuilder::from_varmap(
        &varmap,
        DType::F32,
        &device,
    );
    let model = RecurrentLoopedTransfomer::init(device.clone(), varbuilder)?;
    let tk = Tokenizer::from_pretrained("bert-base-uncased", None)?;
    let input = "Hello Wisfiy";
    let tokens = model.encode(&[input])?;
    let count = tokens.dims()[0];
    println!("Tokens: {:?}", count);
    
    let tokens = tokens.reshape((1,count))?;
    println!("Tokens: {:?}", tokens.dims());

    //let encoding = tk.encode(input, true)?;
    //println!("Tokens from model: {:?}", tokens);
    //println!("Tokens: {:?}", encoding.get_tokens());
    //println!("IDs: {:?}", encoding.get_ids());
    //println!("Hello, world!");
    //let decoded = tk.decode(encoding.get_ids(), true)?;
    //println!("Decoded: {}", decoded);

    //let tokens = encoding.get_ids();
    //let tt: Vec<u32> = tokens.into();
    //let token_tensor = Tensor::new(&[1.0f32,2.0,3.0,4.0,5.0,6.0], &device)?;
    //let token_tensor = Tensor::new(tt, &device)?;
    //println!("{}", token_tensor);
    let out = model.forward(&tokens)?;
    println!("size:{:?}", out.dims()); 
    let decoded = model.decode(&out)?;
    println!("OUTPUT: {:?}", decoded);

    //B S T
    //let response: Vec<String> = model.decode(&out)?;
    //println!("OUTPUT: {}", out);
    Ok(())
}
