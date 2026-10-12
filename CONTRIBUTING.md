# Contributing

Thanks for taking an interest in this repository. It's the Chapter 6 companion to _"Deep
Learning in the Visual Domain: Backpropagation in Theory, Code & Practice for Convolutional
Networks and Vision Transformers"_, and we (Jose and Francois) built it hoping people would
actually use it, poke at it, and make it their own -- not just read it passively.

<br>

## Fork it, break it, extend it
Forking is encouraged, and it's our preferred way for you to make this your own. Swap in a
different vehicle, try a new network architecture in `model_zoo/`, get a different piece of
hardware working as a controller, chase down a bug we missed -- whatever you're curious about,
go for it. You don't need our permission to experiment in your own fork.

<br>

## Reach out
Ran the ViT model and got it to drive a lap flawlessly? Trained something on your own data and
want to compare notes? Fixed something in your fork and want to show it off, or just talk
through an idea before building it? We'd genuinely like to hear about it -- find us at:

**Discord: [https://discord.gg/Drd7QbfzTE](https://discord.gg/Drd7QbfzTE)**
**Email: [miniautonomous@gmail.com](mailto:miniautonomous@gmail.com)**

<br>

## Pull requests
PRs against this repository are accepted, though forking and reaching out (above) is our
preferred way for people to engage with this repo. If you do open one:
* Nothing merges into `main` without a review from Jose or Francois. That's not a judgment on
  your PR -- it's just how we keep this repo matching what the book actually describes, so
  readers following along don't get confused by drift between the two.
* If your PR sits open for a while, it's not being ignored -- reviewing takes us time alongside
  everything else. Feel free to ping us on Discord or by email if it's been a while and you
  haven't heard anything.
* Small, focused PRs are much easier for us to review than large ones. If you're planning
  something big, it's worth reaching out first to talk it through.
* If your change touches `model_zoo/`, running the shape tests first is a quick sanity check:
  ```
  pip install -e .[dev]
  pytest tests/
  ```

<br>

## Known limitations, if you're looking for something to work on
* The CNN-family models (`CNN_LIN`, `CNNgroup_LIN`, `CNN_RNN`, `CNNgroup_RNN`) don't drive as
  well as the Vision Transformer model -- if you improve on this with better training data or
  architecture tweaks, we'd love to hear about it. Note: larger image resolutions can result
  in more robust driving behavior, but they come at the cost of more compute. No free lunches!
  (Well, there are free lunches, but you usually have to listen to a time share spiel first.)
