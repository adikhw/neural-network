def main():
    menus = {
        # "1": run_and_or,
        # "2": run_xor,
        # "3": train_mnist,
        # "4": run_canvas,
        # "5": run_visual
    }

    while True:
        print()
        print("[1]. AND/OR")
        print("[2]. XOR")
        print("[3]. Training MNIST")
        print("[4]. Canvas")
        print("[5]. Visual")
        print("[0]. Exit")

        choice = input("Choice: ").strip()

        if choice == "0":
            break

        if choice not in menus:
            print("Option not available")
        else:
            menus[choice]()


if __name__ == "__main__":
    main()