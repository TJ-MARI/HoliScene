(() => {
  "use strict"

  const get = id => document.getElementById(id)
  const links = window.holiSceneLinks || {}
  const local = location.protocol === "file:" ? {
    code: "../02_inference/README.md",
    model: "../03_model/README.md",
    dataset: "../04_dataset_clean/README.md"
  } : {}

  document.querySelectorAll("[data-link]").forEach(anchor => {
    const key = anchor.dataset.link
    const url = /^https:\/\//i.test(links[key]) ? links[key] : local[key]
    if (url) {
      anchor.href = url
      anchor.hidden = false
    } else if (key !== "paper" && anchor.closest(".resource-list")) {
      anchor.querySelector("span").append(" · Link pending")
    }
  })

  function group(id, change) {
    const wrapper = get(id)
    const buttons = Array.from(wrapper.querySelectorAll("button"))
    wrapper.addEventListener("click", event => {
      const button = event.target.closest("button")
      if (!button) return
      const active = change(button.dataset.value) ?? button.dataset.value
      buttons.forEach(item => item.setAttribute("aria-pressed", String(item.dataset.value === active)))
    })
  }

  function setImage(id, src, alt) {
    const image = get(id)
    if (image.getAttribute("src") !== src) image.src = src
    image.alt = alt
  }

  // Each pair uses two sets of four reference views and two non-overlapping target boxes.
  const pairs = {
    sofas: {
      title: "Similar sofas, distinct details",
      description: "Switch the sofa on the right. The left sofa’s reference views, camera, prompt and seed stay fixed.",
      prompt: "A realistic photograph of a modern living room with two sofas, a light wood floor and soft daylight.",
      noun: "sofa", left: "sofa-plain", view: 3,
      detail: "Three plain back cushions, with no decorative pillows."
    },
    beds: {
      title: "Two beds, one set of pillows",
      description: "The beds share a dark frame and striped bedding. Compare the two headboards.",
      prompt: "A realistic photograph of a spacious guest bedroom with two separate beds, a light wood floor and soft daylight.",
      noun: "bed", left: "bed-pillows", view: 3, right: "bed-plain",
      detail: "Blue-gray pillows cover part of the headboard.",
      other: "The striped headboard is visible above the bedding.",
      alt: "Two matching beds with blue-gray pillows only on the left",
      tip: "The blue-gray pillows belong to the left bed. On the right, the striped headboard stays visible."
    },
    tables: {
      title: "Same shape, different finishes",
      description: "Both round tables have wooden legs. Compare the color of each tabletop with the tips of its legs.",
      prompt: "A realistic photograph of a spacious interior with two tables on a light wood floor in soft daylight.",
      noun: "table", left: "table-blue", view: 1, right: "table-pink",
      detail: "A blue-gray top with matching feet.",
      other: "A dusty pink top with matching feet.",
      alt: "Two round tables with blue-gray and pink tops and matching feet",
      tip: "Each set of feet matches its own tabletop, blue-gray on the left and dusty pink on the right."
    }
  }
  const sofas = {
    red: {
      alt: "A cream three-seat sofa on the left and a low red sofa on the right",
      tip: "The right sofa has a low curved back and slim legs. The left sofa keeps its three plain cushions."
    },
    tufted: {
      alt: "Two pale sofas with a tufted back and patterned pillows on the right",
      tip: "The upholstery colors are similar. Only the right sofa has a tufted back and a row of patterned pillows."
    },
    pillows: {
      alt: "Two cream sofas, with throw pillows only on the right",
      tip: "Only the sofa on the right has the rust and cream throw pillows. The prompt never mentions them."
    }
  }
  const identity = "media/identity/"
  let category = "sofas"
  let style = "pillows"
  function rightObject() {
    return category === "sofas" ? "sofa-" + style : pairs[category].right
  }
  function renderPair() {
    const pair = pairs[category]
    const canChoose = category === "sofas"
    const result = canChoose ? sofas[style] : pair
    const scene = canChoose ? "sofas-" + style : category
    const right = rightObject()
    get("identity-title").textContent = pair.title
    get("identity-description").textContent = pair.description
    get("left-label").textContent = "A  /  Left " + pair.noun + (canChoose ? " · fixed" : "")
    get("left-detail").textContent = pair.detail
    get("right-label").textContent = canChoose ? "B  /  Choose the right sofa" : "B  /  Right " + pair.noun
    get("sofa-choices").hidden = !canChoose
    get("fixed-pair").hidden = canChoose
    setImage("left-ref", identity + pair.left + "-" + pair.view + ".png", "Left " + pair.noun + " reference")
    if (!canChoose) {
      setImage("right-ref", identity + right + "-2.png", "Right " + pair.noun + " reference")
      get("right-detail").textContent = pair.other
    }
    setImage("left-pose", identity + pair.left + "-pose.png", "Target pose of the left " + pair.noun)
    setImage("right-pose", identity + right + "-pose.png", "Target pose of the right " + pair.noun)
    get("identity-prompt").textContent = "“" + pair.prompt + "”"
    setImage("identity-output", identity + scene + ".png", result.alt)
    get("identity-tip").textContent = result.tip
  }
  group("subjects", value => { category = value; renderPair() })
  group("sofa-choices", value => { style = value; renderPair() })
  renderPair()

  const range = get("amount")
  const modes = {
    chair: { label: "Armchair rotation", start: 4, low: "−40°", high: "+40°" },
    sofa: { label: "Sofa scale", start: 6, low: "0.4×", high: "1.2×" }
  }
  let mode = "chair"
  function renderControl() {
    const index = Number(range.value)
    const angle = (index - 4) * 10
    const factor = ((index + 4) / 10).toFixed(1)
    const value = mode === "chair" ? (angle > 0 ? "+" : "") + angle + "°" : factor + "×"
    range.style.setProperty("--progress", (index * 12.5) + "%")
    range.setAttribute("aria-valuetext", mode === "chair" ? angle + " degrees" : factor + " times the original size")
    get("setting").value = value
    const caption = modes[mode].label + " " + value
    const base = "media/" + mode + "/" + index
    setImage("pose-output", base + ".jpg", "Generated living room · " + caption)
    setImage("pose-control", base + "-pose.png", "Target cuboids · " + caption)
  }
  group("mode", value => {
    if (value === mode) return
    mode = value
    const current = modes[mode]
    get("low").textContent = current.low
    get("high").textContent = current.high
    range.value = current.start
    get("mode-label").textContent = current.label
    renderControl()
  })
  range.addEventListener("input", renderControl)
  renderControl()

  const rooms = {
    lounge: { name: "Living room", subjects: ["Armchair", "Sofa", "Coffee table", "Side chair", "Side table", "Ottoman", "Bench"] },
    studio: { name: "Studio", subjects: ["Sofa", "Coffee table", "Bed", "Lounge chair", "Dresser", "Ottoman", "Bench"] }
  }
  let room = "lounge"
  let step = "7"
  function renderStep(count, pane, prefix) {
    const { name, subjects } = rooms[room]
    const item = subjects[count - 1]
    const base = "media/" + room + "/"
    const suffix = room === "lounge" && count === 5 ? ".jpg" : ".png"
    const quantity = count + (count === 1 ? " subject" : " subjects")
    get(pane + "-title").textContent = quantity
    get(pane + "-item").textContent = "+ " + (room === "lounge" && count === 6 ? "Yellow ottoman" : item)
    setImage(prefix + "-ref", base + "item-" + count + ".png", item + " reference")
    setImage(prefix + "-pose", base + "pose-" + count + ".png", name + " target pose · " + quantity)
    setImage(prefix + "-scene", base + "scene-" + count + suffix, name + " with " + subjects.slice(0, count).join(", ").toLowerCase())
  }
  function renderRoom() {
    const compare = step === "compare"
    const { name, subjects } = rooms[room]
    get("steps").parentElement.classList.toggle("comparing", compare)
    get("previous").hidden = !compare
    if (compare) renderStep(6, "previous", "prior")
    renderStep(compare ? 7 : Number(step), "current", "new")
    get("steps").querySelectorAll("button[data-value]:not(#compare)").forEach((button, index) => {
      button.querySelector("span").textContent = subjects[index]
      button.setAttribute("aria-label", "Step " + (index + 1) + ", add " + subjects[index])
    })
    get("count-note").textContent = compare
      ? name + " · The seventh subject is the bench. Steps 6 and 7 use the same prompt and seed, with the first six objects’ references and poses unchanged."
      : name + " · Step " + step + " adds the " + subjects[Number(step) - 1].toLowerCase() + ". Each scene is generated independently. The prompt varies across the sequence."
  }
  group("room", value => { room = value; renderRoom() })
  let lastCount = step
  group("steps", value => {
    step = step === "compare" && value === "compare" ? lastCount : value
    if (step !== "compare") lastCount = step
    renderRoom()
    return step
  })
  renderRoom()

  const viewer = get("viewer")
  const frame = get("view-body")
  const close = viewer.querySelector(".dismiss")
  function show(title, nodes, layout = "") {
    get("view-title").textContent = title
    frame.className = layout
    frame.replaceChildren(...nodes)
    if (!viewer.open) viewer.showModal()
    viewer.scrollTop = 0
  }
  function copyImage(image) {
    const copy = image.cloneNode()
    copy.removeAttribute("id")
    copy.loading = "eager"
    return copy
  }
  document.querySelectorAll("[data-zoom]").forEach(button => {
    button.addEventListener("click", () => {
      const images = Array.from(button.querySelectorAll("img"), copyImage)
      if (button.classList.contains("joint")) {
        show("Target pose · " + category, images, "joint")
      } else {
        show(images[0].alt, images)
      }
    })
  })
  document.querySelectorAll(".detail .crop").forEach(button => {
    button.addEventListener("click", () => {
      const details = Array.from(document.querySelectorAll(".detail"), source => {
        const figure = document.createElement("figure")
        const crop = document.createElement("div")
        crop.className = "crop"
        crop.append(copyImage(source.querySelector("img")))
        figure.append(crop, source.querySelector("figcaption").cloneNode(true))
        return figure
      })
      show("The chair leg and the drawer", details, "closeups")
    })
  })

  function showReferences(groups) {
    const rows = groups.map(([name, path]) => {
      const row = document.createElement("div")
      const label = document.createElement("h4")
      label.textContent = name
      row.append(label)
      for (let n = 1; n <= 4; n++) {
        const image = new Image()
        image.src = path(n)
        image.alt = name + " · view " + n
        const button = document.createElement("button")
        button.className = "image"
        button.append(image)
        button.addEventListener("click", () => {
          const back = document.createElement("button")
          back.className = "subtle"
          back.textContent = "← All views"
          back.addEventListener("click", () => {
            show("Four views per subject", rows, "all")
            button.focus()
          })
          show(image.alt, [back, copyImage(image)], "single-view")
          back.focus()
        })
        row.append(button)
      }
      return row
    })
    show("Four views per subject", rows, "all")
  }
  get("open-refs").addEventListener("click", () => {
    const items = [[2, 1, "Sofa"], [3, 3, "Coffee table"], [1, 2, "Armchair"]]
    showReferences(items.map(([index, selected, name]) => [
      name, view => "media/lounge/item-" + index + (view === selected ? "" : "-alt" + view) + ".png"
    ]))
  })
  get("identity-views").addEventListener("click", () => {
    const { noun, left } = pairs[category]
    const right = rightObject()
    showReferences([
      ["A · Left " + noun, view => identity + left + "-" + view + ".png"],
      ["B · Right " + noun, view => identity + right + "-" + view + ".png"]
    ])
  })
  close.addEventListener("click", () => viewer.close())
  viewer.addEventListener("close", () => { if (!viewer.open) frame.replaceChildren() })
  viewer.addEventListener("click", event => {
    if (event.target !== viewer) return
    const bounds = viewer.getBoundingClientRect()
    if (event.clientX < bounds.left || event.clientX > bounds.right ||
        event.clientY < bounds.top || event.clientY > bounds.bottom) viewer.close()
  })
})()
