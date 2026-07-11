:::mermaid
graph TD
    %% Input Layer
    A([Image Input<br>Image from the cross-modal reasoning dataset]) --> B[Visual Encoder<br>Processes image using BLIP to generate visual rationales]

    %% Visual to Text Bridge
    B --> C[Python Pipeline<br>Alternates reasoning between visual and textual steps; logs each state and ensures modality switching]

    %% Textual Reasoning Module
    C --> D[Textual Reasoning Module<br>Uses Llama-4 to perform chain-of-thought reasoning based on visual rationales]

    %% Visual Verification Module
    D --> E[Visual Verification Module<br>Model verifies hypotheses by re-inspecting the image using CLIP similarity or dot product comparisons]

    %% Reasoning State Manager
    E --> F[Reasoning State Manager<br>Tracks current reasoning steps, known hypotheses, and ensures reasoning state is logged in JSON]

    %% Decision Loop
    F --> G{Reasoning Step Completed?<br>Determines if further visual or textual reasoning steps are needed}
    G -- No --> C
    G -- Yes --> H[Final Answer Prediction<br>Generates final answer and stores reasoning trace and evaluation results in JSON]

    %% Output Layer
    H --> I[Evaluation Metrics<br>Logs final answer accuracy and visual verification success rate]

    %% Dataset Block
    subgraph Dataset
        J[Multi-hop Cross-modal Reasoning Dataset<br>Contains interleaved visual and textual reasoning tasks in JSON format]
    end
    J --> A
    J --> D

    %% Style Enhancements
    style A fill:#f9f,stroke:#333,stroke-width:2px
    style B fill:#bbf,stroke:#333,stroke-width:2px
    style C fill:#bfb,stroke:#333,stroke-width:2px
    style D fill:#ffd580,stroke:#333,stroke-width:2px
    style E fill:#f99,stroke:#333,stroke-width:2px
    style F fill:#fcf,stroke:#333,stroke-width:2px
    style H fill:#bdf,stroke:#333,stroke-width:2px